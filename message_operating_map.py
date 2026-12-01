"""Compatibility entry point for the original campaign command."""
from rowerlib.transistor import operating_map as implementation

if __name__ == "__main__":
    implementation.main()
else:
    import sys
    sys.modules[__name__] = implementation
