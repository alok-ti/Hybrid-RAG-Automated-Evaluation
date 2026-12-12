# Mini Repository Fixture

A small repository used to verify local, test-only ingestion behavior.

## Authentication

The authentication implementation lives in `src/auth.py`.

```python
from src.auth import authenticate

assert authenticate(type("User", (), {"is_active": True})())
```

The fixture contains short source files so each emitted chunk can be checked against its exact inclusive source-line range.
