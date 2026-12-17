# 【最新修改：2026-10-30】支持--config configs/train_v9.ini；显式命令行参数优先。
# --print-config只打印参数并退出；统一短命令python tools/train.py bc负责后台/显卡/日志。
# 配置解析在PyTorch导入和设备选择之前，不改变训练公式或默认长命令行为。
# 【这个文件是做什么的】
# 这是行为克隆（BC）训练脚本。它把历史真实未来轨迹当作老师，
# v9规划头学习未来8秒自车路径，GRU障碍物头学习未来3秒动态障碍物轨迹。
# 新版 Actor 会先用 1D CNN 编码完整道路中心线、边界和相邻车道，再预测轨迹。
#
# 【第一次运行前】
# cd ~/workspace/RL
# source .venv/bin/activate
# nvidia-smi                         # 先确认哪张 GPU 空闲，不能抢别人的卡
#
# 【单张 GPU 训练示例】
# CUDA_VISIBLE_DEVICES=0 vehicle-train-bc artifacts/vehicle_offline_multitask_v9.npz \
#   --device cuda --epochs 50 --batch-size 512 --num-workers 4 \
#   --output artifacts/runs/multitask_v9/bc_best.pt
#
# 【参数怎么理解】
# dataset 是输入 NPZ；--output 是验证集综合轨迹误差最小的模型；--device cuda 表示必须用 GPU；
# CUDA_VISIBLE_DEVICES=0 把物理 0 号卡变成程序看到的 cuda:0。
# 显存不足时优先减小 --eval-batch-size；训练也爆显存时再减小 --batch-size。
# 选模只看 validation，绝不偷看 test。综合分数越小越好：ADE + 0.5*FDE + 0.2*速度MAE。
# 日志会同时打印 train_total/train_plan/train_obs 和 val_total/val_plan/val_obs。
# train_* 是训练集学习误差，val_* 是验证集考试误差；ADE/FDE 是真实米制路径误差。
# 只能使用v9的4283维NPZ；旧v8及更早模型不能继续使用。BC不加入车身安全loss。

import argparse
from pathlib import Path

import numpy as np

from .dataset import VehicleOfflineDataset
from .config import VehicleFootprintConfig
from .feature_layout import v9_training_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train trajectory behavior cloning")
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("--output", default="artifacts/runs/multitask_v9/bc_best.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=256,
                        help="Validation batch size. Lower this first if validation runs out of GPU memory.")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto",
                        help="'auto', 'cpu', 'cuda', or an explicit device such as 'cuda:0'")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-heads", type=int, default=4,
                        help="Multi-head attention heads used by the actor")
    parser.add_argument("--self-attention-layers", type=int, default=2,
                        help="Observation self-attention layers before task heads")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout inside observation self-attention")
    parser.add_argument("--plan-decoder-layers", type=int, default=2,
                        help="Lightweight Transformer decoder layers used by planning head")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--obstacle-weight", type=float, default=0.2,
                        help="Auxiliary obstacle prediction loss weight")
    parser.add_argument("--patience", type=int, default=20,
                        help="Stop after this many epochs without validation improvement; 0 disables")
    from .training_config import parse_training_args
    args = parse_training_args(parser, argv, "bc")
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from .models import TrajectoryActor, trajectory_bc_loss
        from .training import (
            device_metadata, resolve_device, seed_everything, state_dict_to_cpu,
            validation_policy_metrics)
    except ImportError as exc:
        raise SystemExit("PyTorch is required: pip install -e '.[train]'") from exc
    footprint_config = VehicleFootprintConfig()
    if args.eval_batch_size <= 0:
        raise SystemExit("--eval-batch-size must be positive")
    device = resolve_device(args.device)
    seed_everything(args.seed)
    dataset = VehicleOfflineDataset.load(args.dataset)
    observations = dataset.normalized_observations()
    actions = dataset.normalized_actions().reshape(len(dataset), -1)
    obstacle_actions = dataset.normalized_dynamic_obstacle_actions().reshape(len(dataset), -1)
    obstacle_masks = dataset.arrays.get("dynamic_obstacle_action_masks")
    if obstacle_masks is None:
        obstacle_masks = np.zeros((len(dataset), 1, 1), dtype=np.float32)
    from .scenes import SceneBatches, make_sampler
    train = dataset.task_indices("train", "bc")
    validation = dataset.task_indices("validation", "bc")
    sampler = make_sampler(dataset.arrays,train,args.sampling,args.seed,args.sampling_cap)
    batching = (dict(batch_sampler=SceneBatches(sampler,len(train),args.batch_size)) if sampler
                else dict(batch_size=args.batch_size, shuffle=True))
    print("BC eligible=%d sampling=%s" % (len(train), "stratified" if sampler else "uniform"))
    pin_memory = device.type == "cuda" and not args.no_pin_memory
    loader = DataLoader(TensorDataset(
        torch.from_numpy(observations[train]),
        torch.from_numpy(actions[train]),
        torch.from_numpy(obstacle_actions[train]),
        torch.from_numpy(obstacle_masks[train].astype(np.float32))),
        **batching, num_workers=args.num_workers,
        pin_memory=pin_memory)
    actor = TrajectoryActor(
        dataset.observation_dim, actions.shape[1], args.hidden_dim,
        attention_heads=args.attention_heads,
        self_attention_layers=args.self_attention_layers,
        dropout=args.dropout,
        plan_decoder_layers=args.plan_decoder_layers).to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
    best = float("inf")
    epochs_without_improvement = 0
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    print("device=%s torch=%s cuda_runtime=%s" % (device, torch.__version__, torch.version.cuda), flush=True)
    for epoch in range(args.epochs):
        actor.train()
        train_sums = {
            "total": 0.0,
            "plan_total": 0.0,
            "position": 0.0,
            "speed": 0.0,
            "endpoint": 0.0,
            "heading": 0.0,
            "smoothness": 0.0,
            "obstacle_prediction": 0.0,
        }
        train_samples = 0
        for obs, target, obstacle_target, obstacle_mask in loader:
            obs = obs.to(device, non_blocking=pin_memory)
            target = target.to(device, non_blocking=pin_memory)
            obstacle_target = obstacle_target.to(device, non_blocking=pin_memory)
            obstacle_mask = obstacle_mask.to(device, non_blocking=pin_memory)
            loss, parts = trajectory_bc_loss(
                actor(obs), target, dataset.action_shape[0],
                obstacle_target=obstacle_target,
                dynamic_obstacle_masks=obstacle_mask,
                obstacle_weight=args.obstacle_weight)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

            # 日志里要按样本数加权平均，最后显示“这一整个 epoch 平均是多少”。
            # total = plan_total + obstacle_weight * obstacle_prediction。
            batch_size = int(obs.shape[0])
            train_samples += batch_size
            train_sums["total"] += float(loss.detach()) * batch_size
            plan_total = loss.detach() - args.obstacle_weight * parts["obstacle_prediction"].detach()
            train_sums["plan_total"] += float(plan_total) * batch_size
            for name in ("position", "speed", "endpoint", "heading", "smoothness", "obstacle_prediction"):
                train_sums[name] += float(parts[name].detach()) * batch_size
        train_losses = {
            name: value / max(1, train_samples)
            for name, value in train_sums.items()
        }
        actor.eval()
        with torch.no_grad():
            val_sums = {
                "total": 0.0,
                "plan_total": 0.0,
                "position": 0.0,
                "speed": 0.0,
                "endpoint": 0.0,
                "heading": 0.0,
                "smoothness": 0.0,
                "obstacle_prediction": 0.0,
            }
            val_samples = 0
            for start in range(0, len(validation), args.eval_batch_size):
                batch_indices = validation[start:start + args.eval_batch_size]
                val_obs = torch.from_numpy(observations[batch_indices]).to(device)
                val_target = torch.from_numpy(actions[batch_indices]).to(device)
                val_obstacle_target = torch.from_numpy(obstacle_actions[batch_indices]).to(device)
                val_obstacle_mask = torch.from_numpy(
                    obstacle_masks[batch_indices].astype(np.float32)).to(device)
                val_pred = actor(val_obs)
                batch_val_loss, batch_val_parts = trajectory_bc_loss(
                    val_pred, val_target, dataset.action_shape[0],
                    obstacle_target=val_obstacle_target,
                    dynamic_obstacle_masks=val_obstacle_mask,
                    obstacle_weight=args.obstacle_weight)
                batch_val_plan_loss = (
                    batch_val_loss
                    - args.obstacle_weight * batch_val_parts["obstacle_prediction"])
                batch_size = int(len(batch_indices))
                val_samples += batch_size
                val_sums["total"] += float(batch_val_loss) * batch_size
                val_sums["plan_total"] += float(batch_val_plan_loss) * batch_size
                for name in ("position", "speed", "endpoint", "heading", "smoothness", "obstacle_prediction"):
                    val_sums[name] += float(batch_val_parts[name]) * batch_size
            val_losses = {
                name: value / max(1, val_samples)
                for name, value in val_sums.items()
            }
        metrics = validation_policy_metrics(
            actor, observations, dataset.arrays["trajectory_actions"], validation,
            dataset.metadata, device, batch_size=args.eval_batch_size,
            target_xy_actions=dataset.arrays.get("trajectory_xy_actions"),
            raw_observations=dataset.arrays["observations"])
        score = metrics["selection_score"]
        if score < best:
            best = score
            epochs_without_improvement = 0
            torch.save({
                "model": state_dict_to_cpu(actor),
                "metadata": dataset.metadata,
                "observation_dim": dataset.observation_dim,
                "action_dim": actions.shape[1],
                "training": {
                    **device_metadata(device),
                    "seed": args.seed, "sampling": "stratified" if sampler else "uniform", "sampling_cap": args.sampling_cap,
                    "hidden_dim": args.hidden_dim,
                    "attention_heads": args.attention_heads,
                    "self_attention_layers": args.self_attention_layers,
                    "dropout": args.dropout,
                    "plan_decoder_layers": args.plan_decoder_layers,
                    "plan_output_activation": "linear",
                    "obstacle_output_activation": "linear",
                    **v9_training_metadata(footprint_config),
                    "epoch": epoch + 1,
                    "train_losses": train_losses,
                    "validation_loss": float(val_losses["total"]),
                    "validation_losses": val_losses,
                    "validation_metrics": metrics,
                    "obstacle_weight": args.obstacle_weight,
                    "actor_architecture": "v9_grouped_obstacles_gru_body_safety",
                    "selection_rule": "min(ade_m + 0.5*fde_m + 0.2*speed_mae_mps)",
                },
            }, str(output))
        else:
            epochs_without_improvement += 1
        print(
            "epoch=%d "
            "train_total=%.6f train_plan=%.6f train_obs=%.6f "
            "val_total=%.6f val_plan=%.6f val_obs=%.6f "
            "val_pos=%.6f val_speed=%.6f val_endpoint=%.6f val_heading=%.6f val_smooth=%.6f "
            "ade=%.4f fde=%.4f speed_mae=%.4f score=%.6f best=%.6f" %
            (epoch + 1,
             train_losses["total"], train_losses["plan_total"], train_losses["obstacle_prediction"],
             val_losses["total"], val_losses["plan_total"], val_losses["obstacle_prediction"],
             val_losses["position"], val_losses["speed"], val_losses["endpoint"],
             val_losses["heading"], val_losses["smoothness"],
             metrics["ade_m"], metrics["fde_m"], metrics["speed_mae_mps"], score, best), flush=True)
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print("early_stop epoch=%d no_improvement_epochs=%d" %
                  (epoch + 1, epochs_without_improvement), flush=True)
            break


if __name__ == "__main__":
    main()
