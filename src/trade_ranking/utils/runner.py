
import subprocess
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

def run_command(command: List[str], cwd: str = ".") -> Tuple[int, str, str]:
    """
    Runs a command as a subprocess and captures output.
    
    Args:
        command: List of command arguments.
        cwd: Working directory.
        
    Returns:
        Tuple of (return_code, stdout, stderr).
    """
    logger.info(f"Running command: {' '.join(command)}")
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding='utf-8', 
            errors='replace'
        )
        return result.returncode, result.stdout, result.stderr
    except Exception as e:
        logger.error(f"Command execution failed: {e}")
        return -1, "", str(e)

def format_output(return_code: int, stdout: str, stderr: str) -> str:
    """Formats the output for display."""
    status = "SUCCESS" if return_code == 0 else "FAILED"
    output = f"[{status}] Return Code: {return_code}\n"
    if stdout:
        output += f"\n--- STDOUT ---\n{stdout}\n"
    if stderr:
        output += f"\n--- STDERR ---\n{stderr}\n"
    return output
