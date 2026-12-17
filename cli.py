# V9.1：--split-reference 可锁定历史NPZ的采集/分段划分，额外输出场景统计。
# 【历史修改：2026-11-04】生成数据时增加--reward-device auto/cpu/cuda/cuda:N与--reward-batch-size。
# CSV读取/ID对齐仍用CPU；8秒质量评分的几何、插值与窗口聚合优先GPU。
# 例如CUDA_VISIBLE_DEVICES=4 vehicle-build-dataset --data-dir data --reward-device cuda \
#   --output artifacts/vehicle_offline_multitask_v9_trajectory_reward.npz
# 原有NPZ不会自动更新，不在本次代码修改中启动训练或重建全部数据。
# 【这个文件是做什么的】
# 这里实现两个数据准备命令：build_dataset_main 和 calibrate_main。
# 它是命令背后的实际工作代码，一般不要直接执行 `python vehicle_rl/cli.py`。
#
# 【正确用法一：构建离线数据集】
# cd ~/workspace/RL && source .venv/bin/activate
# vehicle-build-dataset --data-dir data \
#   --output artifacts/vehicle_offline_multitask_v91.npz
# 它会同时生成 NPZ 和同名的 `.npz.json` 元数据文件。
# 不填--recording-id时自动发现目录内全部完整批次，按编号排序；启动时打印名单。
# 完整批次必须同时包含egocar、mapinfo、obstacle、taskinfo四个CSV。
# 也可以重复填写--recording-id，只处理指定批次。所有采集的episode先放进一个大池子，
# 再统一划分 train/validation/test，绝不会把同一个 episode 拆开后泄漏到不同集合。
#
# 【正确用法二：标定车辆模型】
# vehicle-calibrate --data-dir data --recording-id 20260730155747 \
#   --output artifacts/vehicle_model.json
# 标定命令有多批数据时仍需明确写recording-id；自动使用全部批次只作用于数据集生成。
# 标定仍使用CPU；数据构建仅奖励重几何部分增加GPU加速。
# 注意：指定已有输出路径会覆盖旧文件，正式操作前应先备份或换新路径。

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import DatasetConfig
from .dataset import (VehicleOfflineDataset, _resolve_recording_id, merge_recording_datasets,
                      discover_recording_ids, RECORDING_SUFFIXES)
from .dynamics import calibrate_vehicle_model, validate_vehicle_model


def build_dataset_main(argv=None):
    parser = argparse.ArgumentParser(description="Build aligned trajectory-action offline data")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--recording-id", action="append", default=None,
        help="Optional recording prefix; omit to use all complete recordings in --data-dir. Repeat to select several.")
    parser.add_argument("--output", default="artifacts/vehicle_offline_multitask_v91.npz")
    parser.add_argument("--split-reference", help="Reference merged NPZ for frozen recording/episode splits")
    parser.add_argument("--reward-device", default="auto", help="Reward geometry device: auto, cpu, cuda or cuda:N")
    parser.add_argument("--reward-batch-size", type=int, default=32, help="Frames per GPU reward batch (lower if memory is limited)")
    args = parser.parse_args(argv)
    recording_ids = args.recording_id
    if recording_ids is None:
        recording_ids = discover_recording_ids(args.data_dir)
        candidates = {
            path.name[:-len('_%s.csv' % suffix)]
            for suffix in RECORDING_SUFFIXES
            for path in Path(args.data_dir).glob('*_%s.csv' % suffix)
        }
        incomplete = sorted(candidates - set(recording_ids))
        if incomplete:
            parser.error("Incomplete recordings in %s: %s. Supply all four CSV files or select complete batches with --recording-id."
                         % (args.data_dir, ', '.join(incomplete)))
        if not recording_ids:
            parser.error("No complete recordings found in %s; need egocar/mapinfo/obstacle/taskinfo CSV files."
                         % args.data_dir)
    print("Building %d recording(s): %s" % (len(recording_ids), ', '.join(recording_ids)), flush=True)
    datasets = [
        VehicleOfflineDataset.from_csv(
            args.data_dir, DatasetConfig(reward_device=args.reward_device,
                                        reward_batch_size=args.reward_batch_size), recording_id=recording_id)
        for recording_id in recording_ids
    ]
    if args.split_reference:
        dataset = merge_recording_datasets(datasets, recording_ids, split_reference=args.split_reference)
    elif len(datasets) == 1:
        dataset = datasets[0]
    else:
        dataset = merge_recording_datasets(datasets, recording_ids)
    dataset.save(args.output)
    if "scene_report" in getattr(dataset, "metadata", {}):
        Path(str(args.output)+".scenes.json").write_text(
            json.dumps(dataset.metadata["scene_report"], ensure_ascii=False, indent=2))
    counts = {split: int(len(dataset.indices(split))) for split in ("train", "validation", "test")}
    print("saved=%s recordings=%s transitions=%d observation_dim=%d action_shape=%s splits=%s" %
          (args.output, recording_ids, len(dataset), dataset.observation_dim,
           dataset.action_shape, counts))


def calibrate_main(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate the kinematic bicycle model")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--recording-id", default=None)
    parser.add_argument("--output", default="artifacts/vehicle_model.json")
    args = parser.parse_args(argv)
    recording_id = _resolve_recording_id(args.data_dir, args.recording_id)
    path = Path(args.data_dir) / ("%s_egocar.csv" % recording_id)
    frame = pd.read_csv(str(path))
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    params = calibrate_vehicle_model(frame)
    metrics = validate_vehicle_model(frame, params)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with open(str(output), "w", encoding="utf-8") as handle:
        json.dump({"parameters": params.to_dict(), "validation": metrics}, handle, indent=2)
    print("saved=%s parameters=%s validation=%s" % (output, params.to_dict(), metrics))
