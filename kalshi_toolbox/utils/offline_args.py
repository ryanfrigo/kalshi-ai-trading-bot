"""Offline reports must not echo private paths or silently replace input arguments."""
import argparse


class OptionsError(Exception):
    pass


class QuietParser(argparse.ArgumentParser):
    def error(self, message):
        # Even the standard usage error can echo a private directory name.
        raise OptionsError


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise OptionsError
        setattr(namespace, self.dest, values)
