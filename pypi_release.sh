#!/bin/bash
# twine asks for the API token (or takes it from TWINE_PASSWORD): never write it into this file.
python -m twine upload dist/* -u __token__
