# 【这个文件是做什么的】
# 这是 `python -m vehicle_rl` 命令的入口，目前只负责两件事：
# 1. build-dataset：把 data/ 中四类 CSV 转换成训练用 NPZ。
# 2. calibrate：根据 egocar CSV 标定车辆模型参数。
#
# 【构建数据的完整命令】
# cd ~/workspace/RL && source .venv/bin/activate
# python -m vehicle_rl build-dataset --data-dir data --output artifacts/vehicle_offline.npz
#
# 【标定车辆模型的完整命令】
# python -m vehicle_rl calibrate --data-dir data --output artifacts/vehicle_model.json
#
# 3. build-evaluation-dataset：把部分新采集完整 episode 加入专用测试集。
# 4. evaluate：统一测试 BC、TD3+BC、IQL。
# 这个入口不负责模型训练；训练请使用对应的 vehicle-train-* 命令。

import argparse

from .cli import build_dataset_main, calibrate_main
from .evaluation import build_evaluation_dataset_main, main as evaluate_main


def main():
    parser = argparse.ArgumentParser(prog="python -m vehicle_rl")
    parser.add_argument("command", choices=[
        "build-dataset", "calibrate", "build-evaluation-dataset", "evaluate"])
    args, remaining = parser.parse_known_args()
    if args.command == "build-dataset":
        build_dataset_main(remaining)
    elif args.command == "calibrate":
        calibrate_main(remaining)
    elif args.command == "build-evaluation-dataset":
        build_evaluation_dataset_main(remaining)
    else:
        evaluate_main(remaining)


if __name__ == "__main__":
    main()
