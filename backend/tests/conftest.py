"""Importing the ORM in unit tests must not require a developer's .env file."""
import os

# The integration tests use only their explicit test URL(s), never this engine.
for key, value in {
    'DB_HOST': '127.0.0.1', 'DB_PORT': '1', 'DB_NAME': 'unused',
    'DB_USER': 'unused', 'DB_PASSWORD': 'unused',
}.items():
    os.environ.setdefault(key, value)
