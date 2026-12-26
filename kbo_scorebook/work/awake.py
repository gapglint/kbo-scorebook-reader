"""오래 돌리는 동안 컴퓨터가 절전으로 들어가지 않게 한다. 화면은 꺼져도 된다. 프로그램이 끝나면 저절로 풀린다."""
import os
import shutil
import subprocess
import sys


def keep():
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))  # 계속 + 시스템이 필요함
        elif sys.platform == "darwin" and shutil.which("caffeinate"):
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except (AttributeError, OSError):
        pass
