"""Administer clinician accounts for the prescription workflow (run on the server).

    python -m app.tools.manage_clinicians create  --username dr.khan --name "Dr A Khan" --council PMDC --registration 12345-P
    python -m app.tools.manage_clinicians verify  --username dr.khan --by "Admin name"
    python -m app.tools.manage_clinicians disable --username dr.khan --by "Admin name"
    python -m app.tools.manage_clinicians list

"verify" records that YOU checked the registration with the medical council
(for example the PMDC online register). The application cannot check a council
register itself; until this is recorded the clinician cannot approve protocols
or authorize prescriptions. Passwords are typed at a hidden prompt and stored
only as salted hashes. Set ANNA_DB_PATH to choose the database.
"""

import argparse
import getpass
import sys

from app.prescriptions import clinician_auth, rx_store


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--username", required=True)
    create.add_argument("--name", required=True)
    create.add_argument("--council", required=True)
    create.add_argument("--registration", required=True)
    for name in ("verify", "disable", "enable"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--username", required=True)
        cmd.add_argument("--by", required=True, help="name of the administrator doing this")
    sub.add_parser("list")
    args = parser.parse_args(argv)

    if args.command == "create":
        password = getpass.getpass("Password (min %d characters): " % clinician_auth.MIN_PASSWORD_LENGTH)
        if password != getpass.getpass("Repeat password: "):
            print("Passwords do not match.", file=sys.stderr)
            return 1
        clinician_id = clinician_auth.register_clinician(args.username, password, args.name, args.council,
                                                         args.registration)
        print(f"Created clinician {clinician_id}. Registration NOT yet checked; run 'verify' after checking it.")
        return 0
    if args.command == "list":
        with rx_store.connection() as conn:
            for row in conn.execute("SELECT id, username, full_name, registration_council, registration_number, "
                                    "registration_verified_by, active FROM clinicians ORDER BY id"):
                print(dict(row))
        return 0
    account = rx_store.clinician_by_username(args.username.lower())
    if account is None:
        print("No such clinician.", file=sys.stderr)
        return 1
    if args.command == "verify":
        rx_store.record_registration_check(account["id"], args.by)
        print("Registration check recorded.")
    else:
        rx_store.set_clinician_active(account["id"], args.command == "enable", f"admin:{args.by}")
        print("Account updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
