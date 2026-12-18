pipeline {
    agent { label 'linux-docker' }
    options {
        timestamps()
        disableConcurrentBuilds()
        timeout(time: 60, unit: 'MINUTES')
    }
    parameters {
        booleanParam(name: 'DEPLOY', defaultValue: false, description: 'Deploy the main branch to the configured VPS')
        string(name: 'VPS_HOST', defaultValue: '', description: 'SSH hostname of the VPS')
        string(name: 'DEPLOY_USER', defaultValue: 'deploy', description: 'SSH user on the VPS')
        string(name: 'DEPLOY_DIR', defaultValue: '/opt/telco-churn', description: 'Directory holding Compose and .env on the VPS')
        string(name: 'TELCO_HTTP_PORT', defaultValue: '8080', description: 'NGINX loopback port on the VPS')
        choice(name: 'COMPOSE_MODE', choices: ['local', 'r2', 'tunnel', 'r2-tunnel'], description: 'Compose files installed on the VPS')
    }
    environment {
        MLFLOW_DISABLE_AGENT_HINT = '1'
        ZENML_ANALYTICS_OPT_IN = 'false'
        DO_NOT_TRACK = '1'
        PYTHONUTF8 = '1'
    }
    stages {
        stage('Test') {
            steps {
                sh '''#!/usr/bin/env bash
set -euo pipefail
uv lock --check
uv sync --locked
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
uv run --locked python tests/ci_fixture.py "$fixture"
uv run --locked python tests/smoke_api.py --mlops-root "$fixture" --batches "$fixture/batches.zip"
uv run --locked python tests/smoke_mlops.py --mlops-root "$fixture"
uv run --locked python tests/smoke_init_train.py --fixture "$fixture"
docker compose --env-file deploy/.env.example -f deploy/compose.yaml config --quiet
docker compose --env-file deploy/.env.example -f deploy/compose.yaml -f deploy/compose.r2.yaml -f deploy/compose.tunnel.yaml config --quiet
'''
            }
        }
        stage('Build') {
            steps {
                sh '''#!/usr/bin/env bash
set -euo pipefail
sha=$(git rev-parse HEAD)
docker build -f deploy/Dockerfile --build-arg "TELCO_GIT_REVISION=$sha" --tag "telco-churn:$sha" .
'''
            }
        }
        stage('Deploy') {
            when { allOf { branch 'main'; expression { params.DEPLOY } } }
            steps {
                sshagent(credentials: ['telco-vps-ssh']) {
                    withCredentials([file(credentialsId: 'telco-vps-known-hosts', variable: 'TELCO_KNOWN_HOSTS')]) {
                        sh '''#!/usr/bin/env bash
set -euo pipefail
[[ "$VPS_HOST" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]]
[[ "$DEPLOY_USER" =~ ^[A-Za-z_][A-Za-z0-9_-]*$ ]]
[[ "$DEPLOY_DIR" =~ ^/[A-Za-z0-9_/.-]+$ ]]
[[ "$TELCO_HTTP_PORT" =~ ^[0-9]{1,5}$ ]] && ((10#$TELCO_HTTP_PORT >= 1 && 10#$TELCO_HTTP_PORT <= 65535))
case "$COMPOSE_MODE" in local|r2|tunnel|r2-tunnel) ;; *) exit 2 ;; esac
sha=$(git rev-parse HEAD)
image=telco-churn:$sha
ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$TELCO_KNOWN_HOSTS")
destination=$DEPLOY_USER@$VPS_HOST
docker image save "$image" | ssh "${ssh_opts[@]}" "$destination" 'docker image load'
ssh "${ssh_opts[@]}" "$destination" "bash -s -- '$DEPLOY_DIR' '$image' '$COMPOSE_MODE' '$TELCO_HTTP_PORT'" < deploy/jenkins_release.sh
'''
                    }
                }
            }
        }
        stage('Smoke test VPS') {
            when { allOf { branch 'main'; expression { params.DEPLOY } } }
            steps {
                sshagent(credentials: ['telco-vps-ssh']) {
                    withCredentials([file(credentialsId: 'telco-vps-known-hosts', variable: 'TELCO_KNOWN_HOSTS')]) {
                        sh '''#!/usr/bin/env bash
set -euo pipefail
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$TELCO_KNOWN_HOSTS" \
    "$DEPLOY_USER@$VPS_HOST" "curl -fsS --max-time 6 'http://127.0.0.1:$TELCO_HTTP_PORT/healthz'"
'''
                    }
                }
            }
        }
    }
}
