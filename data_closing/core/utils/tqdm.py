import multiprocessing as mp
import tqdm


class nesting_tqdm:
    """用于嵌套 tqdm 进度条

    普通 tqdm 用在多线程/多进程的环境下会发生错乱的情况，通过使用 nesting_tqdm 参数可以避免这一情况

    Example:

    ```python
    with nesting_tqdm(data, desc="Nesting tqdm", total=100) as tqdm:
        for d in data:
            pass
    ```
    """
    __GLOBAL_IDX = mp.Value("i", 0)
    __GLOBAL_LOCKER = mp.Lock()
    # 哪些级别以下的 tqdm 进度条完成后会保留在屏幕上。如设定为 0，则只有第一个会保留；设定为 1，则第 1、2 个会保留
    __POSITION_LEAVE_MAX = 0

    def __init__(self, *args, **kwargs) -> None:
        self._tqdm_position = 0
        self._tqdm_args = args
        self._tqdm_kwargs = kwargs
        self._tqdm_instance = None

    @property
    def position(self):
        return self._tqdm_position

    def __enter__(self):
        with nesting_tqdm.__GLOBAL_LOCKER:
            self._tqdm_position = nesting_tqdm.__GLOBAL_IDX.value
            nesting_tqdm.__GLOBAL_IDX.value += 1
        self._tqdm_instance = tqdm.tqdm(
            *self._tqdm_args,
            **self._tqdm_kwargs,
            position=self.position,
            leave=self.position <= nesting_tqdm.__POSITION_LEAVE_MAX)
        return self._tqdm_instance

    def __exit__(self, exc_type, exc_val, exc_tb):
        with nesting_tqdm.__GLOBAL_LOCKER:
            nesting_tqdm.__GLOBAL_IDX.value -= 1
        del self._tqdm_instance
        return False
