# 【最新修改：2026-10-30】统一读取训练INI配置，不导入PyTorch、不查询CUDA、不启动训练。
# common提供公共参数，bc/td3bc/iql覆盖公共参数，命令行显式参数优先。
# 新增--config和--print-config；后者打印生效参数后退出，不读取NPZ、不建立模型。
# 旧的纯命令行方式保持可用。参数拼错或类型不对明确报错，不会静默忽略。
import argparse
import configparser
import json
from pathlib import Path
import sys


ALGORITHMS = ("bc", "td3bc", "iql")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATH_OPTIONS = {"dataset", "output", "init_actor"}


def read_training_config(path):
    config = configparser.ConfigParser(interpolation=None)
    with Path(path).open(encoding="utf-8-sig") as stream:
        config.read_file(stream)
    allowed = {"common", *ALGORITHMS, *("launch." + name for name in ALGORITHMS)}
    unknown = set(config.sections()) - allowed
    if unknown or config.defaults():
        raise ValueError("Unknown INI sections or unsupported DEFAULT section: %s" % sorted(unknown))
    return config


def _convert_value(action, value):
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        try:
            return configparser.ConfigParser.BOOLEAN_STATES[value.lower()]
        except KeyError:
            raise ValueError("%s must be true/false" % action.dest)
    converted = action.type(value) if action.type else value
    if action.choices is not None and converted not in action.choices:
        raise ValueError("%s must be one of %s" % (action.dest, action.choices))
    return converted


def parse_training_args(parser, argv, algorithm):
    if algorithm not in ALGORITHMS:
        raise ValueError("Unknown training algorithm: %s" % algorithm)
    parser.add_argument("--sampling", choices=("auto","uniform","stratified"), default="auto")
    parser.add_argument("--sampling-cap", type=float, default=3.0)
    parser.add_argument("--config", help="INI training config; command-line values override it")
    parser.add_argument("--print-config", action="store_true", help="Print effective arguments and exit without training")
    tokens = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--config")
    preliminary, _ = probe.parse_known_args(tokens)
    configured = {}
    try:
        if preliminary.config:
            ini = read_training_config(preliminary.config)
            if algorithm not in ini:
                raise ValueError("Missing [%s] section" % algorithm)
            values = dict(ini["common"]) if "common" in ini else {}
            values.update(ini[algorithm])
            actions = {action.dest: action for action in parser._actions
                       if action.dest not in {"help", "config", "print_config", "local_rank"}}
            unknown = set(values) - set(actions)
            if unknown:
                raise ValueError("Unknown parameters for %s: %s" % (algorithm, ", ".join(sorted(unknown))))
            for key, value in values.items():
                configured[key] = _convert_value(actions[key], value)
                if key in PATH_OPTIONS:
                    path = Path(configured[key]).expanduser()
                    configured[key] = str(path if path.is_absolute() else (PROJECT_ROOT / path).resolve())
            parser.set_defaults(**configured)
    except (OSError, ValueError, configparser.Error) as exc:
        parser.error(str(exc))
    # argparse的required选项不会因set_defaults满足；仅当配置已提供时临时解除。
    required = [action for action in parser._actions if action.required and action.dest in configured]
    for action in required:
        action.required = False
    try:
        args = parser.parse_args(tokens)
    finally:
        for action in required:
            action.required = True
    if not args.dataset:
        parser.error("dataset is required, either as positional argument or in --config")
    if algorithm != "bc" and not getattr(args, "init_actor", None):
        parser.error("--init-actor or init_actor in config is required")
    if args.print_config:
        print(json.dumps(vars(args), ensure_ascii=False, indent=2))
        raise SystemExit(0)
    return args
