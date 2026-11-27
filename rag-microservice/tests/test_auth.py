import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app.core import auth


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "users.db"
        self.database_patch = patch.object(auth, "AUTH_DB_PATH", self.database_path)
        self.database_patch.start()
        self.environment_patch = patch.dict(os.environ, {"JWT_SECRET_KEY": "s" * 48})
        self.environment_patch.start()

    def tearDown(self):
        self.environment_patch.stop()
        self.database_patch.stop()
        self.temporary_directory.cleanup()

    def test_passwords_and_users_are_persisted_safely(self):
        user = auth.create_user("Alice", "correct-horse")

        self.assertEqual(auth.authenticate_user("ALICE", "correct-horse"), user)
        self.assertIsNone(auth.authenticate_user("alice", "wrong-password"))
        with self.assertRaises(HTTPException) as error:
            auth.create_user("alice", "another-password")
        self.assertEqual(error.exception.status_code, 409)

    def test_token_authenticates_only_an_existing_user(self):
        user = auth.create_user("alice", "correct-horse")
        token = auth.create_access_token(user["id"])
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

        self.assertEqual(auth.get_current_user(credentials), user)
        with self.assertRaises(HTTPException) as error:
            auth.get_current_user(None)
        self.assertEqual(error.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
