import subprocess
import logging
import os
import time

from typing import List, Dict, Optional, Tuple


class ShellCommandWrapper:
    """外部 Shell 命令包装器"""

    def __init__(self, executable: str, default_timeout: int = 60):
        """
        初始化命令包装器

        Args:
            executable: 可执行文件路径
            default_timeout: 默认超时时间(秒)
        """
        self.executable = executable
        self.default_timeout = default_timeout
        self.logger = logging.getLogger(self.__class__.__name__)

        # 验证可执行文件是否存在
        if not os.path.exists(executable) and not self._which(executable):
            self.logger.warning(f"可执行文件 '{executable}' 未找到")

    def _which(self, program: str) -> Optional[str]:
        """检查程序是否在 PATH 中"""
        def is_exe(fpath):
            return os.path.isfile(fpath) and os.access(fpath, os.X_OK)

        fpath, _ = os.path.split(program)
        if fpath:
            if is_exe(program):
                return program
        else:
            for path in os.environ.get("PATH", "").split(os.pathsep):
                exe_file = os.path.join(path, program)
                if is_exe(exe_file):
                    return exe_file
        return None

    def run(self,
            args: Optional[List[str]] = None,
            input_data: Optional[str] = None,
            env: Optional[Dict[str, str]] = None,
            timeout: Optional[int] = None,
            check: bool = True,
            capture_output: bool = True,
            cwd: Optional[str] = None) -> Tuple[subprocess.CompletedProcess, str, str]:
        """
        运行命令并返回结果

        Args:
            args: 命令参数列表
            input_data: 标准输入数据
            env: 环境变量
            timeout: 超时时间(秒)
            check: 是否检查返回码
            capture_output: 是否捕获输出
            cwd: 工作目录

        Returns:
            (CompletedProcess 实例, 标准输出, 标准错误)

        Raises:
            subprocess.TimeoutExpired: 命令执行超时
            subprocess.CalledProcessError: 命令返回非零状态码
            Exception: 其他异常
        """
        args = args or []
        timeout = timeout or self.default_timeout

        cmd = [self.executable] + args

        start_time = time.time()
        self.logger.debug(f"执行命令: {' '.join(cmd)}")
        print(cmd)

        try:
            # 执行命令
            result = subprocess.run(
                cmd,
                input=input_data.encode('utf-8') if input_data else None,
                capture_output=capture_output,
                text=True,
                check=check,
                env=env,
                timeout=timeout,
                cwd=cwd
            )

            execution_time = time.time() - start_time
            self.logger.debug(f"命令执行完成，耗时 {execution_time:.2f}s, 返回码: {result.returncode}")

            return result, result.stdout, result.stderr

        except subprocess.TimeoutExpired as e:
            self.logger.error(f"命令执行超时(>{timeout}s): {e}")
            raise
        except subprocess.CalledProcessError as e:
            self.logger.error(f"命令执行失败，返回码: {e.returncode}")
            self.logger.error(f"错误输出: {e.stderr}")
            raise
        except Exception as e:
            self.logger.error(f"命令执行异常: {str(e)}")
            raise

    def run_safe(self,
                 *args,
                 **kwargs) -> Tuple[bool,
                                    Optional[subprocess.CompletedProcess],
                                    Optional[str],
                                    Optional[str]]:
        """
        安全执行命令，不抛出异常

        Returns:
            (成功标志, 结果对象, 标准输出, 标准错误)
        """
        try:
            kwargs['check'] = False  # 不要抛出异常
            result, stdout, stderr = self.run(*args, **kwargs)
            success = result.returncode == 0
            return success, result, stdout, stderr
        except Exception as e:
            self.logger.error(f"安全执行命令失败: {str(e)}")
            return False, None, None, None
