import subprocess
import os
import time

from typing import List, Dict, Optional, Tuple
from loguru import logger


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

        # 验证可执行文件是否存在
        if not os.path.exists(executable) and not self._which(executable):
            logger.warning(f"'{executable}' is not found")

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
        logger.trace(f"execution commands: {' '.join(cmd)}")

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
            logger.trace(
                f"execution finished, time: {execution_time:.2f}s, return code: {result.returncode}")

            return result, result.stdout, result.stderr

        except subprocess.TimeoutExpired as e:
            logger.error(f"execution timeout(>{timeout}s): {e}")
            raise
        except subprocess.CalledProcessError as e:
            logger.error(f"execution failed, return code: {e.returncode}")
            logger.error(f"execution failed, stderr: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"execution abnormal failed: {str(e)}")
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
            logger.error(f"run safe failed, but won't raise exception: {str(e)}")
            return False, None, None, None
