
import pytest
from unittest.mock import patch, MagicMock
from trade_ranking.utils.runner import run_command, format_output

def test_run_command_success():
    with patch("subprocess.run") as mock_run:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "Success Output"
        mock_result.stderr = ""
        mock_run.return_value = mock_result
        
        code, out, err = run_command(["ls", "-l"])
        
        assert code == 0
        assert out == "Success Output"
        assert err == ""
        mock_run.assert_called_once()

def test_run_command_failure():
    with patch("subprocess.run") as mock_run:
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""
        mock_result.stderr = "Error Occurred"
        mock_run.return_value = mock_result
        
        code, out, err = run_command(["invalid_cmd"])
        
        assert code == 1
        assert out == ""
        assert err == "Error Occurred"

def test_format_output():
    formatted = format_output(0, "Out", "Err")
    assert "[SUCCESS]" in formatted
    assert "--- STDOUT ---" in formatted
    assert "Out" in formatted
    assert "--- STDERR ---" in formatted
    assert "Err" in formatted
    
    formatted_fail = format_output(1, "", "Err")
    assert "[FAILED]" in formatted
