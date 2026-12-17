# 【v9说明】使用新建4283维数据和v9 GRU BC权重；车身尺寸/0.5米净空在config.py配置。
# 静态几何重叠乘1000；动态真实标签优先；道路覆盖不足比例打印在日志中。
# 旧--static-safe-margin/--dynamic-safe-distance参数不再接受；不修改reward。
# 【最新修改：2026-10-30】支持--config configs/train_v9.ini；显式命令行参数优先。
# --print-config只打印参数并退出；统一短命令python tools/train.py iql负责后台/多卡/日志。
# 配置解析在PyTorch导入和DDP初始化之前，不改变训练目标、初始化或保存逻辑。
# 【这个文件是做什么的】
# 这是 IQL（Implicit Q-Learning）离线强化学习脚本。
# 它只使用已有 NPZ 数据训练 Actor、双 Q 网络和 Value 网络，不会在线驾驶或采集新数据。
# Actor、双 Q 和 V 网络现在各自使用 1D CNN 读取完整道路折线。
#
# 【运行前必须做】
# 先完成数据检查和 BC 基线；打开终端进入 RL，激活 .venv，再用 nvidia-smi 找空闲卡。
#
# 【单张 GPU 训练示例】
# cd ~/workspace/RL && source .venv/bin/activate
# CUDA_VISIBLE_DEVICES=0 vehicle-train-iql artifacts/vehicle_offline.npz \
#   --device cuda --steps 100000 --batch-size 512 \
#   --expectile 0.7 --temperature 3.0 \
#   --init-actor artifacts/runs/current/bc_best.pt --eval-interval 5000 \
#   --output artifacts/iql_actor.pt
#
# 【三张 GPU 分布式训练示例】
# CUDA_VISIBLE_DEVICES=3,4,5 torchrun --nproc_per_node=3 -m vehicle_rl.train_iql \
#   artifacts/vehicle_offline_multitask_v9.npz --device cuda --steps 100000 \
#   --batch-size 256 --init-actor artifacts/runs/multitask_v9/bc_best.pt \
#   --output artifacts/runs/multitask_v9/iql_best.pt
#
# 【注意事项】
# --steps 是更新次数，不是 epoch；--expectile 和 --temperature 会明显影响策略保守程度。
# 必须用 --init-actor 指向同一数据集训练出的最佳 BC；脚本会先加载 BC，再训练 IQL。
# step 0 的 BC 起点单独保存为 `*_initial_bc.pt`；--output 只比较至少经过一次
# RL 更新后的验证节点。即使所有 RL 节点都不如 BC，也会保存其中最好的一个。
# 只能使用新版1096维 NPZ；旧1096维/旧132维数据和旧模型检查点不兼容。

import argparse
from pathlib import Path

import numpy as np

from .dataset import VehicleOfflineDataset
from .config import VehicleFootprintConfig
from .feature_layout import v9_training_metadata
from .normalization import require_corrected_normalization


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train an Implicit Q-Learning trajectory policy")
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("--output", default="artifacts/runs/multitask_v9/iql_best.pt")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=3.0)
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
    parser.add_argument("--init-actor", required=True,
                        help="Best BC checkpoint trained with exactly the same dataset")
    parser.add_argument("--obstacle-weight", type=float, default=0.2,
                        help="Auxiliary obstacle prediction loss weight")
    parser.add_argument("--road-center-weight", type=float, default=0.05)
    parser.add_argument("--road-offroad-weight", type=float, default=0.5)
    parser.add_argument("--static-obstacle-weight", type=float, default=0.3)
    parser.add_argument("--dynamic-collision-weight", type=float, default=0.3)
    parser.add_argument("--centerline-free-m", type=float, default=0.5)
    parser.add_argument("--static-safe-margin", type=float, default=None, help="Removed in v9")
    parser.add_argument("--dynamic-safe-distance", type=float, default=None, help="Removed in v9")
    parser.add_argument("--eval-interval", type=int, default=5000)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--local-rank", type=int, default=None,
                        help="Passed by older torchrun versions; normally use LOCAL_RANK env")
    from .training_config import parse_training_args
    args = parse_training_args(parser, argv, "iql")
    try:
        import torch
        from .models import TrajectoryActor, TwinCritic, ValueNetwork, actor_plan_output, actor_obstacle_output, obstacle_prediction_loss
        from .safety_losses import trajectory_safety_loss
        from .training import (
            make_target_network, evaluating_for_target,
            cleanup_distributed_training, device_metadata, distributed_barrier,
            initialize_actor_from_checkpoint, is_main_process, seed_everything,
            setup_distributed_training, state_dict_to_cpu, unwrap_distributed,
            validation_policy_metrics, wrap_distributed)
    except ImportError as exc:
        raise SystemExit("PyTorch is required: pip install -e '.[train]'") from exc
    if args.static_safe_margin is not None or args.dynamic_safe_distance is not None:
        parser.error("V9: configure VehicleFootprintConfig.safety_margin_m in config.py; old point-distance thresholds are removed")
    footprint_config = VehicleFootprintConfig()
    distributed_state = setup_distributed_training(args.device)
    device = distributed_state["device"]
    main_process = is_main_process(distributed_state)
    seed_everything(args.seed + int(distributed_state["rank"]))
    data = VehicleOfflineDataset.load(args.dataset)
    require_corrected_normalization(data.metadata)
    raw_obs_all = data.arrays["observations"].astype(np.float32)
    obs = data.normalized_observations()
    next_obs = data.normalize_observation_values(data.arrays["next_observations"])
    actions = data.normalized_actions().reshape(len(data), -1).astype(np.float32)
    obstacle_actions = data.normalized_dynamic_obstacle_actions().reshape(len(data), -1).astype(np.float32)
    obstacle_masks = data.arrays.get("dynamic_obstacle_action_masks", np.zeros((len(data), 1, 1), dtype=np.float32)).astype(np.float32)
    rewards = data.arrays["rewards"].astype(np.float32)
    done = (data.arrays["terminals"] | data.arrays["timeouts"]).astype(np.float32)
    from .scenes import make_sampler
    indices = data.task_indices("train","rl")
    validation = data.task_indices("validation","bc")
    sampler = make_sampler(data.arrays, indices, args.sampling,
                           args.seed+int(distributed_state["rank"]), args.sampling_cap)
    if main_process:
        print("RL eligible=%d sampling=%s" % (len(indices), "stratified" if sampler else "uniform"))
    action_dim = actions.shape[1]
    actor = TrajectoryActor(
        data.observation_dim, action_dim, args.hidden_dim,
        attention_heads=args.attention_heads,
        self_attention_layers=args.self_attention_layers,
        dropout=args.dropout,
        plan_decoder_layers=args.plan_decoder_layers).to(device)
    initialization = initialize_actor_from_checkpoint(
        actor, args.init_actor, data, args.hidden_dim,
        attention_heads=args.attention_heads,
        self_attention_layers=args.self_attention_layers,
        dropout=args.dropout,
        plan_decoder_layers=args.plan_decoder_layers)
    critic = TwinCritic(data.observation_dim, action_dim, args.hidden_dim).to(device)
    value = ValueNetwork(data.observation_dim, args.hidden_dim).to(device)
    actor = wrap_distributed(actor, distributed_state)
    critic = wrap_distributed(critic, distributed_state)
    value = wrap_distributed(value, distributed_state)
    # DDP先同步各卡在线Critic，再复制目标；目标固定eval，关闭Dropout。
    critic_target = make_target_network(critic)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.learning_rate)
    value_opt = torch.optim.Adam(value.parameters(), lr=args.learning_rate)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    initial_output = output.with_name(output.stem + "_initial_bc" + output.suffix)
    best_score = float("inf")

    def evaluate_and_maybe_save(step):
        nonlocal best_score
        distributed_barrier(distributed_state)
        if not main_process:
            distributed_barrier(distributed_state)
            return
        actor_for_eval = unwrap_distributed(actor)
        metrics = validation_policy_metrics(
            actor_for_eval, obs, data.arrays["trajectory_actions"], validation,
            data.metadata, device, batch_size=args.eval_batch_size,
            target_xy_actions=data.arrays.get("trajectory_xy_actions"),
            raw_observations=raw_obs_all)
        eligible = step > 0
        improved = eligible and metrics["selection_score"] < best_score
        if improved:
            best_score = metrics["selection_score"]
        destination = output if improved else initial_output if step == 0 else None
        if destination is not None:
            torch.save({
                "model": state_dict_to_cpu(unwrap_distributed(actor)),
                "metadata": data.metadata,
                "observation_dim": data.observation_dim,
                "action_dim": action_dim,
                "training": {
                    **device_metadata(device),
                    "algorithm": "iql",
                    "seed": args.seed, "sampling": "stratified" if sampler else "uniform", "sampling_cap": args.sampling_cap,
                    "hidden_dim": args.hidden_dim,
                    "attention_heads": args.attention_heads,
                    "self_attention_layers": args.self_attention_layers,
                    "dropout": args.dropout,
                    "plan_decoder_layers": args.plan_decoder_layers,
                    "plan_output_activation": "linear",
                    "obstacle_output_activation": "linear",
                    **v9_training_metadata(footprint_config),
                    "step": int(step),
                    "distributed": bool(distributed_state["distributed"]),
                    "world_size": int(distributed_state["world_size"]),
                    "batch_size_per_process": int(args.batch_size),
                    "effective_batch_size": int(args.batch_size * distributed_state["world_size"]),
                    "requested_steps": args.steps,
                    "validation_metrics": metrics,
                    "selection_rule": "min(ade_m + 0.5*fde_m + 0.2*speed_mae_mps)",
                    "selection_role": (
                        "initial_bc_reference" if step == 0 else "best_after_rl_update"),
                    "step_zero_excluded_from_rl_best": True,
                    "obstacle_weight": args.obstacle_weight,
                    "safety_loss_weights": {
                        "road_center": args.road_center_weight,
                        "road_offroad": args.road_offroad_weight,
                        "static_obstacle": args.static_obstacle_weight,
                        "dynamic_collision": args.dynamic_collision_weight,
                        "centerline_free_m": args.centerline_free_m,
                        "safety_margin_m": footprint_config.safety_margin_m,
                    },
                    "actor_architecture": "v9_grouped_obstacles_gru_body_safety",
                    "rl_action": "planning_head_only",
                    "initial_actor_checkpoint": initialization,
                },
            }, str(destination))
        print("validation step=%d ade=%.4f fde=%.4f speed_mae=%.4f score=%.6f best_rl=%s saved_best=%s" %
              (step, metrics["ade_m"], metrics["fde_m"], metrics["speed_mae_mps"],
               metrics["selection_score"],
               "none" if not np.isfinite(best_score) else "%.6f" % best_score, improved), flush=True)
        distributed_barrier(distributed_state)

    if main_process:
        print("device=%s torch=%s cuda_runtime=%s init_actor=%s distributed=%s world_size=%d effective_batch=%d" %
              (device, torch.__version__, torch.version.cuda, args.init_actor,
               distributed_state["distributed"], distributed_state["world_size"],
               args.batch_size * distributed_state["world_size"]), flush=True)
    evaluate_and_maybe_save(0)
    try:
        for step in range(args.steps):
            batch = (indices[sampler.draw(args.batch_size)] if sampler else
                     np.random.choice(indices, args.batch_size, replace=len(indices)<args.batch_size))
            o = torch.as_tensor(obs[batch], device=device)
            no = torch.as_tensor(next_obs[batch], device=device)
            a = torch.as_tensor(actions[batch], device=device)
            r = torch.as_tensor(rewards[batch, None], device=device)
            d = torch.as_tensor(done[batch, None], device=device)
            with torch.no_grad():
                tq1, tq2 = critic_target(o, a); target_q = torch.minimum(tq1, tq2)
            difference = target_q - value(o)
            weight = torch.where(difference > 0, args.expectile, 1.0 - args.expectile)
            value_loss = (weight * difference.pow(2)).mean()
            value_opt.zero_grad(); value_loss.backward(); value_opt.step()
            with torch.no_grad(), evaluating_for_target(value) as target_value:
                backup = r + args.discount * (1.0 - d) * target_value(no)
            q1, q2 = critic(o, a)
            critic_loss = (q1 - backup).pow(2).mean() + (q2 - backup).pow(2).mean()
            critic_opt.zero_grad(); critic_loss.backward(); critic_opt.step()
            with torch.no_grad(), evaluating_for_target(value) as target_value:
                q1a, q2a = critic_target(o, a)
                advantage = torch.minimum(q1a, q2a) - target_value(o)
                exp_weight = torch.exp(args.temperature * advantage).clamp(max=100.0)
            actor_output = actor(o)
            plan_action = actor_plan_output(actor_output)
            obstacle_target = torch.as_tensor(obstacle_actions[batch], device=device)
            obstacle_mask = torch.as_tensor(obstacle_masks[batch], device=device)
            raw_obs = torch.as_tensor(raw_obs_all[batch], device=device)
            aux_obstacle_loss = obstacle_prediction_loss(
                actor_obstacle_output(actor_output), obstacle_target,
                dynamic_obstacle_masks=obstacle_mask)
            _, safety_parts = trajectory_safety_loss(
                actor_output, raw_obs, data.metadata,
                dynamic_obstacle_masks=obstacle_mask,
                dynamic_obstacle_targets=obstacle_target,
                centerline_free_m=args.centerline_free_m,
                footprint_config=footprint_config)
            safety_loss = (
                args.road_center_weight * safety_parts["road_center"]
                + args.road_offroad_weight * safety_parts["road_offroad"]
                + args.static_obstacle_weight * safety_parts["static_obstacle"]
                + args.dynamic_collision_weight * safety_parts["dynamic_collision"])
            actor_plan_loss = (exp_weight * (plan_action - a).pow(2).mean(dim=1, keepdim=True)).mean()
            actor_loss = actor_plan_loss + args.obstacle_weight * aux_obstacle_loss + safety_loss
            actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()
            for target_param, param in zip(critic_target.parameters(), unwrap_distributed(critic).parameters()):
                target_param.data.mul_(0.995).add_(param.data, alpha=0.005)
            if main_process and (step + 1) % 1000 == 0:
                print("step=%d value=%.6f critic=%.6f actor_total=%.6f actor_plan=%.6f "
                      "actor_obs=%.6f road_center=%.6f road_offroad=%.6f static_obs=%.6f dynamic_collision=%.6f road_coverage_skipped=%.4f" %
                      (step + 1, float(value_loss), float(critic_loss), float(actor_loss),
                       float(actor_plan_loss), float(aux_obstacle_loss),
                       float(safety_parts["road_center"]), float(safety_parts["road_offroad"]),
                       float(safety_parts["static_obstacle"]), float(safety_parts["dynamic_collision"]), float(safety_parts["road_coverage_skipped_fraction"])), flush=True)
            if (step + 1) % args.eval_interval == 0 or step + 1 == args.steps:
                evaluate_and_maybe_save(step + 1)
    finally:
        cleanup_distributed_training(distributed_state)


if __name__ == "__main__":
    main()
