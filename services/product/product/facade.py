"""Forward historical module patch points to the implementations using them."""
import sys
from types import ModuleType


def install_facade(module_name, modules, consumer_names=()):
    class Facade(ModuleType):
        def __setattr__(self, name, value):
            if name.startswith("__"):
                return super().__setattr__(name, value)
            original = vars(self).get(name)
            for module in modules:
                if name in vars(module):
                    setattr(module, name, value)
            for consumer_name in consumer_names:
                consumer = sys.modules.get(consumer_name)
                if consumer is not None and name in vars(consumer) and vars(consumer)[name] is original:
                    setattr(consumer, name, value)
            super().__setattr__(name, value)

    sys.modules[module_name].__class__ = Facade
