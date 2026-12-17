# 【这个文件是做什么的】
# 这是三个训练脚本共用的 GPU 小工具，不是独立训练入口。
# 它负责解析 `auto/cpu/cuda/cuda:N`、统一随机种子、开启 CUDA TF32，
# 保存 CPU 版模型权重、计算验证集 ADE/FDE/速度误差，并安全地把最佳 BC Actor
# 交给 TD3+BC 或 IQL。加载时会检查网络尺寸和归一化参数，防止拿错模型或数据集。
#
# 【你需要直接运行它吗】
# 不需要。train_bc.py、train_td3bc.py、train_iql.py 会自动调用这里。
#
# 【设备选择规则】
# `--device auto`：有 CUDA 就用 GPU，没有就回退 CPU；
# `--device cuda`：必须找到 GPU，否则明确报错；正式服务器训练建议使用这个选项。
# 配合 `CUDA_VISIBLE_DEVICES=<物理卡号>` 时，程序内部通常只看到 `cuda:0`。
#
# 修改设备解析后，至少要做一个小模型前向/反向 CUDA smoke，防止训练静默跑到 CPU。

import os
import random
import copy
from contextlib import contextmanager

import numpy as np
import torch

from .feature_layout import (
    EGO_ACTION_DIM,
    ROAD_POINT_FEATURE_COUNT,
    ROAD_POINTS_PER_POLYLINE,
    ROAD_POLYLINE_COUNT,
    ROAD_POLYLINE_NAMES,
    ROAD_POLYLINE_SLICE,
)
from .geometry import slv_to_xyv
from .models import actor_plan_output


def make_target_network(synchronized_model):
    """必须在DDP同步在线网络后调用，确保各卡复制相同参数作为目标网络。

    目标网络只提供标准答案，不通过反向传播训练；参数继续由原来的软更新维护。
    eval关闭Dropout，避免同一状态的标准答案无故随机波动。
    """
    target = copy.deepcopy(unwrap_distributed(synchronized_model))
    target.requires_grad_(False)
    target.eval()
    return target


@contextmanager
def evaluating_for_target(model):
    """临时关闭目标前向的Dropout，退出后精确恢复每个子模块原有模式。

    IQL的Value既要训练，也要生成Critic目标，因此不能永久eval。
    调用方仍需no_grad；eval本身不关闭梯度。返回未包装模块，避免无梯度目标
    前向进入DDP的训练管理流程。不更改需要反传的那次Value前向。
    """
    base = unwrap_distributed(model)
    modes = [(module, module.training) for module in base.modules()]
    base.eval()
    try:
        yield base
    finally:
        for module, training in modes:
            module.training = training


CENTERLINE_INDEX = ROAD_POLYLINE_NAMES.index("centerline_points")


def _centerline_from_observation(observation):
    road = observation[ROAD_POLYLINE_SLICE].reshape(
        ROAD_POLYLINE_COUNT, ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT)
    center = road[CENTERLINE_INDEX]
    return center[center[:, ROAD_POINT_FEATURE_COUNT - 1] > 0.5, :2]


def planning_actions_to_xy(actions, observations, metadata):
    """Convert v6 [s,l,v] actions to [x,y,v] for metric calculation.

    v5/v4 数据没有 action_coordinate 标记时，直接把 action 当作 x/y/v。
    """
    coordinate = metadata.get("action_coordinate") or metadata.get(
        "observation_layout", {}).get("ego_action_coordinate")
    if coordinate != "centerline_frenet_slv":
        return np.asarray(actions, dtype=np.float32)
    converted = []
    for action, observation in zip(np.asarray(actions), np.asarray(observations)):
        centerline = _centerline_from_observation(observation)
        converted.append(slv_to_xyv(action, centerline))
    return np.asarray(converted, dtype=np.float32)


def resolve_device(requested):
    """Resolve a CLI device string and fail clearly when CUDA is unavailable."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA was requested but PyTorch cannot access a GPU. "
                "Check the PyTorch build, NVIDIA driver, and CUDA_VISIBLE_DEVICES."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(
                "CUDA device %d was requested, but only %d visible device(s) were found."
                % (device.index, torch.cuda.device_count())
            )
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    return device


def setup_distributed_training(requested_device):
    """Return device/rank information for normal single-process or torchrun DDP.

    小学生版：
    - 普通命令启动：只有一个进程，正常用一张卡。
    - torchrun 启动：每张 GPU 会启动一个进程，每个进程只管自己的那张卡。

    `WORLD_SIZE > 1` 说明现在是 torchrun 多卡训练。
    """
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if not distributed:
        device = resolve_device(requested_device)
        return {
            "distributed": False,
            "rank": 0,
            "local_rank": 0,
            "world_size": 1,
            "device": device,
        }

    if requested_device == "cpu":
        raise SystemExit("Distributed TD3+BC/IQL training expects CUDA GPUs, not --device cpu")
    if not torch.cuda.is_available():
        raise SystemExit("torchrun started, but PyTorch cannot access CUDA GPUs")
    if local_rank >= torch.cuda.device_count():
        raise SystemExit(
            "LOCAL_RANK=%d but only %d visible CUDA device(s). Check CUDA_VISIBLE_DEVICES."
            % (local_rank, torch.cuda.device_count()))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return {
        "distributed": True,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": device,
    }


def is_main_process(distributed_state):
    return int(distributed_state.get("rank", 0)) == 0


def distributed_barrier(distributed_state):
    if not distributed_state.get("distributed", False):
        return
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()


def cleanup_distributed_training(distributed_state):
    if not distributed_state.get("distributed", False):
        return
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_distributed(module, distributed_state):
    """Wrap a module in DistributedDataParallel only when torchrun is active.

    小学生版：
    DDP 像三个同学一起写作业，每一步都要对答案。
    但当前 Actor 是多任务/多分支网络，有些 step 可能只用到一部分分支参数。
    find_unused_parameters=True 就是告诉 DDP：
    “如果这一步有些参数没用到，别炸，继续同步用到的部分。”
    """
    if not distributed_state.get("distributed", False):
        return module
    from torch.nn.parallel import DistributedDataParallel
    return DistributedDataParallel(
        module,
        device_ids=[distributed_state["local_rank"]],
        output_device=distributed_state["local_rank"],
        find_unused_parameters=True,
    )


def unwrap_distributed(module):
    """Return the real module, whether it is plain nn.Module or DDP-wrapped."""
    return module.module if hasattr(module, "module") else module


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_to_cpu(module):
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def device_metadata(device):
    result = {
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
    }
    if device.type == "cuda":
        result["cuda_device_name"] = torch.cuda.get_device_name(device)
    return result


def validation_policy_metrics(actor, observations, target_actions, indices, metadata,
                              device, batch_size=1024, target_xy_actions=None,
                              raw_observations=None):
    """Measure physical trajectory errors on validation rows without using test data."""
    indices = np.asarray(indices, dtype=np.int64)
    if not len(indices):
        raise ValueError("A non-empty validation split is required for best-model selection")
    was_training = actor.training
    actor.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = torch.as_tensor(
                observations[indices[start:start + batch_size]], device=device)
            outputs.append(actor_plan_output(actor(batch)).cpu().numpy())
    if was_training:
        actor.train()
    target = np.asarray(target_actions[indices], dtype=np.float32)
    flat_prediction = np.concatenate(outputs, axis=0)
    prediction = flat_prediction.reshape(target.shape)
    center = np.asarray(metadata["action_center"], dtype=np.float32)
    scale = np.asarray(metadata["action_scale"], dtype=np.float32)
    prediction = prediction * scale + center
    metric_target = (
        np.asarray(target_xy_actions[indices], dtype=np.float32)
        if target_xy_actions is not None else
        np.asarray(target_actions[indices], dtype=np.float32)
    )
    metric_observations = (
        np.asarray(raw_observations[indices], dtype=np.float32)
        if raw_observations is not None else
        np.asarray(observations[indices], dtype=np.float32)
    )
    prediction_xy = planning_actions_to_xy(prediction, metric_observations, metadata)
    target_xy = (
        metric_target if target_xy_actions is not None
        else planning_actions_to_xy(metric_target, metric_observations, metadata)
    )
    position_error = np.linalg.norm(prediction_xy[..., :2] - target_xy[..., :2], axis=2)
    speed_error = np.abs(prediction_xy[..., 2] - target_xy[..., 2])
    result = {
        "ade_m": float(position_error.mean()),
        "fde_m": float(position_error[:, -1].mean()),
        "speed_mae_mps": float(speed_error.mean()),
    }
    result["selection_score"] = (
        result["ade_m"] + 0.5 * result["fde_m"] + 0.2 * result["speed_mae_mps"])
    return result


def initialize_actor_from_checkpoint(actor, checkpoint_path, dataset, hidden_dim,
                                     attention_heads=4, self_attention_layers=2,
                                     dropout=0.1, plan_decoder_layers=2):
    """Load a BC Actor only when dimensions and normalization exactly match the dataset."""
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    from .feature_layout import validate_checkpoint_pose_layout
    validate_checkpoint_pose_layout(checkpoint["metadata"])
    checkpoint_training = checkpoint.get("training", {})
    from .feature_layout import validate_v9_training_metadata
    validate_v9_training_metadata(checkpoint_training)
    # 去掉 Tanh 会改变同一组权重的输出，禁止静默混用旧 BC 与新规划头。
    saved_activation = checkpoint_training.get("plan_output_activation", "tanh")
    if saved_activation != actor.plan_output_activation:
        raise ValueError(
            "BC checkpoint plan_output_activation=%s, requested=%s. "
            "Retrain BC with the current uncapped planning output before RL training."
            % (saved_activation, actor.plan_output_activation))
    # 同一组权重在 tanh/linear 下含义不同；旧 BC 不能直接当成新线性预测头初始化。
    saved_obstacle_activation = checkpoint_training.get("obstacle_output_activation", "tanh")
    if saved_obstacle_activation != actor.obstacle_output_activation:
        raise ValueError(
            "BC checkpoint obstacle_output_activation=%s, requested=%s. "
            "Retrain BC with the current uncapped obstacle output before RL training."
            % (saved_obstacle_activation, actor.obstacle_output_activation))
    expected_action_dim = int(np.prod(dataset.action_shape))
    if int(checkpoint.get("observation_dim", -1)) != dataset.observation_dim:
        raise ValueError("BC checkpoint observation dimension does not match the dataset")
    if int(checkpoint.get("action_dim", -1)) != expected_action_dim:
        raise ValueError("BC checkpoint action dimension does not match the dataset")
    checkpoint_hidden = int(checkpoint_training.get("hidden_dim", hidden_dim))
    if checkpoint_hidden != hidden_dim:
        raise ValueError(
            "BC checkpoint hidden_dim=%d, requested hidden_dim=%d" %
            (checkpoint_hidden, hidden_dim))
    checkpoint_heads = int(checkpoint_training.get("attention_heads", attention_heads))
    if checkpoint_heads != int(attention_heads):
        raise ValueError(
            "BC checkpoint attention_heads=%d, requested attention_heads=%d" %
            (checkpoint_heads, int(attention_heads)))
    checkpoint_layers = int(checkpoint_training.get("self_attention_layers", self_attention_layers))
    if checkpoint_layers != int(self_attention_layers):
        raise ValueError(
            "BC checkpoint self_attention_layers=%d, requested self_attention_layers=%d" %
            (checkpoint_layers, int(self_attention_layers)))
    checkpoint_dropout = float(checkpoint_training.get("dropout", dropout))
    if abs(checkpoint_dropout - float(dropout)) > 1e-12:
        raise ValueError(
            "BC checkpoint dropout=%g, requested dropout=%g" %
            (checkpoint_dropout, float(dropout)))
    checkpoint_plan_decoder_layers = int(checkpoint_training.get(
        "plan_decoder_layers", plan_decoder_layers))
    if checkpoint_plan_decoder_layers != int(plan_decoder_layers):
        raise ValueError(
            "BC checkpoint plan_decoder_layers=%d, requested plan_decoder_layers=%d" %
            (checkpoint_plan_decoder_layers, int(plan_decoder_layers)))
    for key in ("observation_mean", "observation_std", "action_center", "action_scale"):
        checkpoint_value = np.asarray(checkpoint["metadata"][key])
        dataset_value = np.asarray(dataset.metadata[key])
        if checkpoint_value.shape != dataset_value.shape or not np.allclose(
                checkpoint_value, dataset_value, rtol=1e-6, atol=1e-7):
            raise ValueError("BC checkpoint normalization '%s' does not match the dataset" % key)
    actor.load_state_dict(checkpoint["model"], strict=True)
    return {
        "path": str(checkpoint_path),
        "bc_training": checkpoint_training,
    }
