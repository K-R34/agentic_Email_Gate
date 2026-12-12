import argparse
import random
from uuid import uuid4

import server
from flask import jsonify


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the supplied mock API server.")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional random seed for repeatable demonstration runs",
    )
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    instance_id = str(uuid4())

    def agent_state():
        return jsonify(
            instance_id=instance_id,
            fees={case_id: case["fees"] for case_id, case in server.CASES_DB.items()},
        )

    server.app.add_url_rule("/agent-state", "agent_state", agent_state)
    server.app.run(host="127.0.0.1", port=args.port, use_reloader=False)


if __name__ == "__main__":
    main()
