"""Grant or remove the HR role. Takes effect immediately, even while the server runs.

Usage:
    python scripts/set_role.py                     # list accounts
    python scripts/set_role.py <username> hr
    python scripts/set_role.py <username> employee
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.accounts import ROLES, list_users, set_role  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Show accounts or change a user's role.")
    parser.add_argument("username", nargs="?")
    parser.add_argument("role", nargs="?", choices=ROLES)
    args = parser.parse_args()

    if args.username is None:
        for user in list_users():
            print(f"{user.role:<10}{user.username}")
        return 0
    if args.role is None:
        parser.error("role is required")
    if not set_role(args.username, args.role):
        print(f"No account named '{args.username}'. Register it in the app first.")
        return 1
    print(f"{args.username} is now {args.role}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
