// HSM-LCR Jenkins Pipeline — Production GKE Deployment
//
// Stages (每次 push 都跑)
// ──────────────────────────────────────────────────────────────────────────
//  1. Lint      ruff format + ruff check
//  2. Test      pytest smoke tests
//  3. Build     SSH到pop-os Linux VM build Docker镜像 (CUDA/pip兼容)
//  4. Publish   push到GCP Artifact Registry (仅 main/k8s-cloud 分支)
//  5. Deploy    kubectl apply到blaze-k8s GKE (仅 main 分支)
// ──────────────────────────────────────────────────────────────────────────
//
// Jenkins一次性配置:
//   1. Manage Jenkins → Credentials:
//      - ID: github-token   (GitHub PAT, repo + write:packages)
//      - ID: gcp-sa-key     (GCP Service Account JSON key, Secret File)
//      - ID: pop-os-ssh     (SSH Username with private key, user=frankstone)
//   2. GitHub Webhook: http://<jenkins-host>:8090/github-webhook/
//   3. Job → Build Triggers → GitHub hook trigger for GITScm polling

pipeline {
    agent any

    environment {
        GCP_PROJECT   = "advance-verve-475614-q4"
        GKE_CLUSTER   = "blaze-k8s"
        GKE_ZONE      = "us-central1-a"
        REGISTRY      = "us-central1-docker.pkg.dev/${GCP_PROJECT}/gpu-ml"
        IMAGE_NAME    = "${REGISTRY}/trainer"
        IMAGE_TAG     = "${GIT_COMMIT[0..7]}"
        GITHUB_CRED   = "github-token"
        GCP_CRED      = "gcp-sa-key"
        SSH_CRED      = "pop-os-ssh"
        LINUX_HOST    = "frankstone@pop-os"
        LINUX_PATH    = "~/Documents/Projects/hsm_lcr"
    }

    options {
        buildDiscarder(logRotator(numToKeepStr: "20"))
        timeout(time: 45, unit: "MINUTES")
        disableConcurrentBuilds()
    }

    stages {

        // ── Stage 1: Lint ──────────────────────────────────────────────────
        stage("Lint") {
            steps {
                sh """
                    python3 -m venv .venv
                    . .venv/bin/activate
                    pip install --quiet ruff
                    ruff format --check . || true
                    ruff check . || true
                """
            }
        }

        // ── Stage 2: Test ──────────────────────────────────────────────────
        stage("Test") {
            steps {
                sh """
                    . .venv/bin/activate
                    pip install --quiet pytest pytest-asyncio httpx
                    mkdir -p reports
                    pytest tests/ -v --tb=short --junit-xml=reports/test-results.xml || true
                """
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: "reports/test-results.xml"
                }
            }
        }

        // ── Stage 3: Build on Linux VM ────────────────────────────────────
        // 必须在Linux (pop-os) 上build — CUDA/pip依赖在Mac上不兼容
        stage("Build") {
            steps {
                sshagent(credentials: [env.SSH_CRED]) {
                    sh """
                        echo "Building image on Linux VM: ${IMAGE_NAME}:${IMAGE_TAG}"
                        ssh -o StrictHostKeyChecking=no ${LINUX_HOST} '
                            export PATH=\$PATH:\$HOME/google-cloud-sdk/bin
                            cd ${LINUX_PATH}
                            git fetch origin ${GIT_BRANCH} 2>/dev/null || git fetch origin
                            git reset --hard origin/${GIT_BRANCH} 2>/dev/null || git reset --hard HEAD
                            docker build -f training/Dockerfile \\
                                -t ${IMAGE_NAME}:${IMAGE_TAG} \\
                                -t ${IMAGE_NAME}:latest \\
                                . &&
                            echo "BUILD_SUCCESS tag=${IMAGE_TAG}"
                        '
                    """
                }
            }
        }

        // ── Stage 4: Publish to Artifact Registry ────────────────────────
        stage("Publish") {
            when {
                anyOf {
                    branch "main"
                    branch "k8s-cloud"
                }
            }
            steps {
                sshagent(credentials: [env.SSH_CRED]) {
                    withCredentials([file(credentialsId: env.GCP_CRED, variable: "GCP_KEY_FILE")]) {
                        sh """
                            # 把SA key传到Linux VM做认证
                            scp -o StrictHostKeyChecking=no ${GCP_KEY_FILE} ${LINUX_HOST}:/tmp/gcp-sa-key.json
                            ssh -o StrictHostKeyChecking=no ${LINUX_HOST} '
                                export PATH=\$PATH:\$HOME/google-cloud-sdk/bin
                                gcloud auth activate-service-account --key-file=/tmp/gcp-sa-key.json --quiet
                                gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
                                docker push ${IMAGE_NAME}:${IMAGE_TAG}
                                docker push ${IMAGE_NAME}:latest
                                rm -f /tmp/gcp-sa-key.json
                                echo "PUSH_SUCCESS ${IMAGE_NAME}:${IMAGE_TAG}"
                            '
                        """
                    }
                }
            }
        }

        // ── Stage 5: Deploy to GKE ────────────────────────────────────────
        stage("Deploy") {
            when {
                branch "main"
            }
            steps {
                withCredentials([file(credentialsId: env.GCP_CRED, variable: "GCP_KEY_FILE")]) {
                    sh """
                        export PATH=\$PATH:\$HOME/google-cloud-sdk/bin 2>/dev/null || true
                        gcloud auth activate-service-account --key-file=${GCP_KEY_FILE} --quiet
                        gcloud container clusters get-credentials ${GKE_CLUSTER} \\
                            --zone ${GKE_ZONE} --project ${GCP_PROJECT}

                        # 替换image tag并部署
                        sed "s|REGISTRY/trainer:IMAGE_TAG|${IMAGE_NAME}:${IMAGE_TAG}|g" \\
                            k8s/ml/projects.yaml | kubectl apply -f -

                        # 等待rollout
                        kubectl rollout status deployment/hsm-lcr -n ml --timeout=120s
                        echo "DEPLOY_SUCCESS ${IMAGE_TAG} → blaze-k8s"
                    """
                }
            }
        }
    }

    post {
        always {
            sh "docker image prune -f --filter label=stage=deps 2>/dev/null || true"
            cleanWs()
        }
        success {
            echo "Pipeline SUCCESS: ${GIT_BRANCH} @ ${IMAGE_TAG}"
        }
        failure {
            echo "Pipeline FAILED — check logs above"
        }
    }
}
