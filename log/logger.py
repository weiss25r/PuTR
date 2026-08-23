import os
import json
import argparse
import yaml

from tqdm import tqdm
from typing import List, Any

from log.log import MetricLog
from utils.utils import is_main_process

"""
Tensorboard is disabled because it needs protobuf<3.21 and numpy<2 and it breaks opencv. 
Compability is guaranteed
"""

class ProgressLogger:
    def __init__(self, total_len: int, head: str = None, only_main: bool = True):
        self.only_main = only_main
        if (self.only_main and is_main_process()) or (self.only_main is False):
            self.total_len = total_len
            self.tqdm = tqdm(total=total_len)
            self.head = head
        else:
            self.total_len = None
            self.tqdm = None
            self.head = None

    def update(self, step_len: int, **kwargs: Any):
        if (self.only_main and is_main_process()) or (self.only_main is False):
            self.tqdm.set_description(self.head)
            self.tqdm.set_postfix(**kwargs)
            self.tqdm.update(step_len)
        else:
            return


class Logger:
    """
    Log information.
    """
    def __init__(self, logdir: str, only_main: bool = True):
        self.only_main = only_main
        if (self.only_main and is_main_process()) or (self.only_main is False):
            self.logdir = logdir
            os.makedirs(self.logdir, exist_ok=True)
        else:
            self.logdir = None
        self.tb_iters_logger = None
        self.tb_epochs_logger = None
        return

    def show(self, head: str = "", log: str | dict | MetricLog = ""):
        if (self.only_main and is_main_process()) or (self.only_main is False):
            print(f"{head} {log}")
        else:
            pass
        return

    def write(self, head: str = "", log: dict | str | MetricLog = "", filename: str = "log.txt", mode: str = "a"):
        """
        Logger write a log to a file.

        Args:
            head: Log head like self.show.
            log: A log.
            filename: Write file name.
            mode: Open file with this mode.
        """
        if (self.only_main and is_main_process()) or (self.only_main is False):
            if isinstance(log, dict):
                if head != "":
                    raise Warning("Log is a dict, Do not support 'head' attr.")
                if len(filename) > 5 and filename[-5:] == ".yaml":
                    self.write_dict_to_yaml(log, filename, mode)
                elif len(filename) > 5 and filename[-5:] == ".json":
                    self.write_dict_to_json(log, filename, mode)
                elif len(filename) > 4 and filename[-4:] == ".txt":
                    self.write_dict_to_json(log, filename, mode)
                else:
                    raise RuntimeError("Filename '%s' is not supported for dict log." % filename)
            elif isinstance(log, MetricLog):
                with open(os.path.join(self.logdir, filename), mode=mode) as f:
                    f.write(f"{head} {log}\n")
            elif isinstance(log, str):
                with open(os.path.join(self.logdir, filename), mode=mode) as f:
                    f.write(f"{head} {log}\n")
            else:
                raise RuntimeError("Log type '%s' is not supported." % type(log))
        else:
            pass
        return

    def write_dict_to_yaml(self, log: dict, filename: str, mode: str = "w"):
        """
        Logger writes a dict log to a .yaml file.

        Args:
            log: A dict log.
            filename: A yaml file's name.
            mode: Open with this mode.
        """
        with open(os.path.join(self.logdir, filename), mode=mode) as f:
            yaml.dump(log, f, allow_unicode=True)
        return

    def write_dict_to_json(self, log: dict, filename: str, mode: str = "w"):
        """
        Logger writes a dict log to a .json file.

        Args:
            log (dict): A dict log.
            filename (str): Log file's name.
            mode (str): File writing mode, "w" or "a".
        """
        with open(os.path.join(self.logdir, filename), mode=mode) as f:
            f.write(json.dumps(log, indent=4))
            f.write("\n")
        return

    def tb_add_scalar(self, tag: str, scalar_value: float, global_step: int, mode: str):
        """No-op, kept for call compatibility with train_engine.py."""
        return

    def tb_add_metric_log(self, log: MetricLog, steps: int, mode: str):
        """No-op, kept for call compatibility with train_engine.py."""
        return

    def tb_add_git_version(self, git_version: str):
        """No-op, kept for call compatibility with train_engine.py."""
        return


def parser_to_dict(log: argparse.ArgumentParser) -> dict:
    opts_dict = dict()
    for k, v in vars(log).items():
        if v:
            opts_dict[k] = v
    return opts_dict
