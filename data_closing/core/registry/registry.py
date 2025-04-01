from typing import Dict, Any, Type, Optional, Union, List, Callable
import yaml  # type: ignore
import inspect


class Registry:
    """
    注册表类，用于管理和构建模块。

    属性:
        _name (str): 注册表的名称。
        _module_dict (Dict[str, Type]): 存储模块名称和模块类的字典。
    """

    def __init__(self, name: str):
        """
        初始化注册表。

        参数:
            name (str): 注册表的名称。
        """
        self._name = name
        self._module_dict: Dict[str, Type] = {}

    def __len__(self) -> int:
        """
        返回注册表中模块的数量。

        返回:
            int: 模块数量。
        """
        return len(self._module_dict)

    def __contains__(self, key: str) -> bool:
        """
        检查模块是否在注册表中。

        参数:
            key (str): 模块名称。

        返回:
            bool: 如果模块存在则返回 True，否则返回 False。
        """
        return key in self._module_dict

    def __repr__(self) -> str:
        """
        返回注册表的字符串表示形式。

        返回:
            str: 注册表的字符串表示。
        """
        format_str = f"{self._name} Registry with {len(self)} modules: \n"
        for name, module_class in self._module_dict.items():
            format_str += (
                f"  - {name}: {module_class.__module__}.{module_class.__name__}\n"
            )
        return format_str

    @property
    def name(self) -> str:
        """
        获取注册表的名称。

        返回:
            str: 注册表名称。
        """
        return self._name

    @property
    def module_dict(self) -> Dict[str, Type]:
        """
        获取注册表中的模块字典。

        返回:
            Dict[str, Type]: 模块字典。
        """
        return self._module_dict

    def get(self, key: str) -> Type:
        """
        根据名称获取模块类。

        参数:
            key (str): 模块名称。

        返回:
            Type: 模块类。

        异常:
            KeyError: 如果模块名称不在注册表中。
        """
        if key not in self._module_dict:
            raise KeyError(f"{key} is not registered in {self.name} registry")
        return self._module_dict[key]

    def register_module(self, name: Optional[str] = None) -> Callable:
        """
        注册模块类。

        参数:
            name (Optional[str]): 模块名称。如果未提供，则使用类名。

        返回:
            Callable: 用于注册模块的装饰器。
        """

        def _register(cls: Type) -> Type:
            module_name = name
            if module_name is None:
                module_name = cls.__name__

            if module_name in self._module_dict:
                raise ValueError(
                    f"{module_name} is already registered in {self.name} registry"
                )

            self._module_dict[module_name] = cls
            return cls

        return _register

    def build(self, cfg: Dict[str, Any], **kwargs) -> Any:
        """
        根据配置构建模块实例。

        参数:
            cfg (Dict[str, Any]): 配置字典，必须包含键 '__type__'。
            **kwargs: 额外的参数。

        返回:
            Any: 构建的模块实例。

        异常:
            KeyError: 如果配置中缺少 '__type__' 键。
            TypeError: 如果缺少必需的初始化参数。
        """
        if "__type__" not in cfg:
            raise KeyError(f"Config must contain the key '__type__', but got {cfg}")

        obj_type = cfg.pop("__type__")
        obj_cls = self.get(obj_type)

        args = {**cfg, **kwargs}

        for key, value in args.items():
            if isinstance(value, dict) and "__type__" in value:
                nested_registry = find_registry_for_type(value["__type__"])
                if nested_registry:
                    args[key] = nested_registry.build(value)
                else:
                    args[key] = self.build(value)

        sig = inspect.signature(obj_cls.__init__)
        valid_args = {}
        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue
            if param_name in args:
                valid_args[param_name] = args[param_name]
            elif param.default is inspect.Parameter.empty:
                raise TypeError(
                    f"Missing required argument '{param_name}' for {obj_cls.__name__}"
                )

        return obj_cls(**valid_args)


def build_from_yaml(yaml_path: str, registry: Registry, **kwargs) -> Any:
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    if "config" not in config:
        raise KeyError(f"YAML file must contain a 'config' section, but got {config}")

    return registry.build(config["config"], **kwargs)


LOADER = Registry("loader")
EXTRACTOR = Registry("extractor")
FILTER = Registry("filter")
SAVER = Registry("saver")

_REGISTRY_MAP = {
    "loader": LOADER,
    "extractor": EXTRACTOR,
    "filter": FILTER,
    "saver": SAVER,
}


def find_registry_for_type(type_name: str) -> Optional[Registry]:
    for registry in _REGISTRY_MAP.values():
        if type_name in registry:
            return registry
    return None


def register_loader(name: Optional[str] = None) -> Callable:
    return LOADER.register_module(name)


def register_extractor(name: Optional[str] = None) -> Callable:
    return EXTRACTOR.register_module(name)


def register_filter(name: Optional[str] = None) -> Callable:
    return FILTER.register_module(name)


def register_saver(name: Optional[str] = None) -> Callable:
    return SAVER.register_module(name)
