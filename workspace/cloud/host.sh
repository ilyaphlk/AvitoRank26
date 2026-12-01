#!/usr/bin/env bash
# Use the persistent instance HOST_INSTANCE_ID (cloud.env) for jobs: unlike launch.sh workers it keeps its disk
# between runs and is stopped, not terminated. Everything lives in ~/ranker on it (own Python 3.11 venv; the
# AMI's Python is untouched).
#
#   host.sh start | stop | ip
#   host.sh setup                 # venv + latest code from S3 + raw data from S3 (idempotent, rerun after push_code.sh)
#   host.sh run NAME -- COMMAND   # COMMAND in the background in ~/ranker/project; survives a dropped connection
#   host.sh log NAME [LINES]      # tail of ~/ranker/logs/NAME.log; "EXIT <code>" is its last line once finished
#   host.sh ssh [COMMAND]
set -euo pipefail
source "$(dirname "$0")/cloud.env"
id="${HOST_INSTANCE_ID}"

ip() { aws ec2 describe-instances --instance-ids "${id}" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
remote() { ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "ubuntu@$(ip)" "$@"; }

case "${1:-}" in
  start)
    aws ec2 start-instances --instance-ids "${id}" --query 'StartingInstances[0].CurrentState.Name' --output text
    aws ec2 wait instance-running --instance-ids "${id}"
    until remote true 2> /dev/null; do sleep 5; done  # sshd up
    echo "running at $(ip)" ;;
  stop)
    aws ec2 stop-instances --instance-ids "${id}" --query 'StoppingInstances[0].CurrentState.Name' --output text ;;
  ip) ip ;;
  ssh) shift; remote "$@" ;;
  setup)
    remote "PREFIX='${PREFIX}' AWS_DEFAULT_REGION='${AWS_DEFAULT_REGION}' bash -s" << 'EOF'
set -euo pipefail
mkdir -p ~/ranker/project ~/ranker/logs && cd ~/ranker
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/0.6.0/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
code=$(aws s3 cp "${PREFIX}/code/LATEST" - | tr -d '[:space:]')
rm -rf project/workspace/src project/workspace/config project/workspace/tests project/workspace/cloud  # code only
aws s3 cp "${PREFIX}/code/${code}.tar.gz" - --only-show-errors | tar -xz -C project
[ -d venv ] || uv venv -q -p 3.11 venv
VIRTUAL_ENV=~/ranker/venv uv pip install -q -r project/requirements.txt
aws s3 sync "${PREFIX}/data/raw" project/data/raw --only-show-errors
venv/bin/python project/workspace/cloud/dev_layout.py project/data
echo "code ${code}; $(nproc) CPUs; $(free -g | awk '/Mem/ {print $2}') GiB RAM; $(df -h ~ | awk 'NR==2 {print $4}') free"
EOF
    ;;
  run)
    name="$2"; shift 2; [ "$1" = "--" ] && shift
    # ssh -f: the session goes to the background once connected (a plain ssh stayed attached to the job).
    ssh -f -n -o StrictHostKeyChecking=accept-new "ubuntu@$(ip)" "cd ~/ranker/project && PREFIX='${PREFIX}' AWS_DEFAULT_REGION='${AWS_DEFAULT_REGION}' \
      PYTHONPATH=\$HOME/ranker/project/workspace/src PATH=\$HOME/ranker/venv/bin:\$PATH \
      setsid nohup bash -c $(printf '%q' "ulimit -n \$(ulimit -Hn); $* ; echo \"EXIT \$?\"") > ~/ranker/logs/${name}.log 2>&1 < /dev/null & echo started ${name}" ;;
  log) remote "tail -n ${3:-40} ~/ranker/logs/$2.log" ;;
  *) sed -n '2,12p' "$0" >&2; exit 2 ;;
esac
