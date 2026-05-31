import os
import sys
import logging
import subprocess
from pathlib import Path
from typing import List, Union, Optional

# Color prefixes for console logging
class LogColors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# Helper functions for printing colored messages
def print_info(msg: str):
    print(f"{LogColors.OKBLUE}[INFO] {msg}{LogColors.ENDC}")
    logging.info(msg)

def print_success(msg: str):
    print(f"{LogColors.OKGREEN}[SUCCESS] {msg}{LogColors.ENDC}")
    logging.info(f"SUCCESS: {msg}")

def print_warning(msg: str):
    print(f"{LogColors.WARNING}[WARNING] {msg}{LogColors.ENDC}", file=sys.stderr)
    logging.warning(msg)

def print_error(msg: str):
    print(f"{LogColors.FAIL}[ERROR] {msg}{LogColors.ENDC}", file=sys.stderr)
    logging.error(msg)

def setup_logger(log_file: Optional[Path] = None):
    """
    Sets up the global Python logging config. Logs to log_file if provided.
    """
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=handlers,
        force=True
    )

def run_command(
    cmd: List[str],
    cwd: Optional[Path] = None,
    log_file: Optional[Path] = None,
    shell: bool = False
) -> subprocess.CompletedProcess:
    """
    Runs a subprocess command, capturing stdout and stderr line-by-line in real-time.
    Prints to standard out and writes to log_file if provided.
    """
    cmd_str = " ".join(str(c) for c in cmd)
    logging.info(f"Executing command in CWD={cwd or os.getcwd()}: {cmd_str}")
    
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n\n--- Executing Command at {subprocess.check_output('echo %date% %time%', shell=True).decode('utf-8').strip()} ---\n")
            f.write(f"Command: {cmd_str}\n")
            f.write(f"CWD: {cwd or os.getcwd()}\n")
            f.write("-" * 80 + "\n")
            
    # Start the process
    # Under Windows, shell=True may be needed if paths have spaces or for specific built-in shell commands.
    # By default, we use shell=False unless explicitly requested or running on Windows with custom PATH executables
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, # Redirect stderr to stdout so we capture both in order
            text=True,
            bufsize=1,
            cwd=str(cwd) if cwd else None,
            shell=shell
        )
    except FileNotFoundError as e:
        err_msg = f"Failed to execute command '{cmd[0]}'. File not found. Is it in your PATH?"
        print_error(err_msg)
        raise RuntimeError(err_msg) from e
        
    # Read stdout in real-time
    output_lines = []
    if process.stdout:
        for line in iter(process.stdout.readline, ''):
            clean_line = line.strip('\r\n')
            # Print to stdout/stderr
            print(f"  {clean_line}")
            output_lines.append(line)
            # Write to log file if open
            if log_file:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(line)
                    
        process.stdout.close()
        
    return_code = process.wait()
    full_output = "".join(output_lines)
    
    if return_code != 0:
        err_msg = f"Command failed with exit code {return_code}: {cmd_str}"
        print_error(err_msg)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\nERROR: Command failed with exit code {return_code}\n")
        raise subprocess.CalledProcessError(return_code, cmd, output=full_output)
        
    return subprocess.CompletedProcess(cmd, return_code, stdout=full_output)
