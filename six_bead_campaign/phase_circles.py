"""Compatibility entry point for the original campaign command."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rowerlib.transistor import phase_circles as implementation

if __name__ == "__main__":
    implementation.main()
else:
    import sys
    sys.modules[__name__] = implementation
