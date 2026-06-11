// HSM-LCR Jenkins Declarative Pipeline
//
// Stages (每次 push 都跑)
// ──────────────────────────────────────────────────────────────────────────
//  1. Lint      ruff format + ruff check (快速代码质量门禁)
//  2. Test      pytest smoke tests (验证核心逻辑，不依赖外部服务)
//  3. Build     docker build → image tagged with git short SHA
//  4. Publish   docker push → GitHub Container Registry (仅 main 分支)
//  5. Deploy    docker compose up -d (仅 main 分支)
// ──────────────────────────────────────────────────────────────────────────
//
// GitHub 集成配置 (一次性操作):
//   1. Jenkins → Manage Jenkins → Credentials → GitHub Token
//      ID: github-token  (repo + write:packages 权限)
//   2. GitHub repo → Settings → Webhooks → Add webhook
//      URL: http://<jenkins-host>:8080/github-webhook/
//      Content-Type: application/json
//      Events: Just the push event
//   3. Jenkins job → Build Triggers → 勾选 "GitHub hook trigger for GITScm polling"
// ──────────────────────────────────────────────────────────────────────────

pipeline {
    agent any

    // ── 环境变量 ────────────────────────────────────────────────────────────
    environment {
        // GitHub Container Registry image name — 改成你的 GitHub 用户名/组织
        GITHUB_ORG    = "blazefrankstone"
        IMAGE_NAME    = "ghcr.io/${GITHUB_ORG}/hsm-lcr-api"
        // Short git SHA is used as the Docker image tag for full traceability
        IMAGE_TAG     = "${GIT_COMMIT[0..7]}"
        // Jenkins credential IDs (在 Jenkins → Credentials 中配置)
        GITHUB_CRED   = "github-token"    // GitHub Personal Access Token
        DEPLOY_HOST   = "deploy-server"   // SSH credential for deploy target
    }

    // ── Pipeline options ────────────────────────────────────────────────────
    options {
        buildDiscarder(logRotator(numToKeepStr: "20"))
        timeout(time: 30, unit: "MINUTES")
        disableConcurrentBuilds()
    }

    // ── Stages ──────────────────────────────────────────────────────────────
    stages {

        // ── Stage 1: Lint ──────────────────────────────────────────────────
        // 快速检查，任何 push 都会跑
        stage("Lint") {
            steps {
                sh """
                    python3 -m venv .venv
                    . .venv/bin/activate
                    pip install --quiet ruff
                    echo "=== Format check ==="
                    ruff format --check .
                    echo "=== Lint check ==="
                    ruff check .
                """
            }
        }

        // ── Stage 2: Test ──────────────────────────────────────────────────
        // Smoke tests — 不依赖 Neo4j / Milvus / Redis
        stage("Test") {
            steps {
                sh """
                    . .venv/bin/activate
                    pip install --quiet pytest pytest-asyncio httpx
                    pytest tests/ -v --tb=short --junit-xml=reports/test-results.xml
                """
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: "reports/test-results.xml"
                }
            }
        }

        // ── Stage 3: Build ────────────────────────────────────────────────
        stage("Build") {
            steps {
                sh "docker build -t ${IMAGE_NAME}:${IMAGE_TAG} -t ${IMAGE_NAME}:latest ."
                echo "Built image: ${IMAGE_NAME}:${IMAGE_TAG}"
            }
        }

        // ── Stage 4: Publish ──────────────────────────────────────────────
        // 只在 main 分支推送镜像
        stage("Publish") {
            when {
                branch "main"
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: "${GITHUB_CRED}",
                    usernameVariable: "GHCR_USER",
                    passwordVariable: "GHCR_TOKEN"
                )]) {
                    sh """
                        echo "${GHCR_TOKEN}" | docker login ghcr.io -u "${GHCR_USER}" --password-stdin
                        docker push ${IMAGE_NAME}:${IMAGE_TAG}
                        docker push ${IMAGE_NAME}:latest
                    """
                }
            }
        }

        // ── Stage 5: Deploy ───────────────────────────────────────────────
        // 只在 main 分支部署，拉新镜像后重启 API 容器
        stage("Deploy") {
            when {
                branch "main"
            }
            steps {
                sh """
                    export HSM_IMAGE_TAG=${IMAGE_TAG}
                    docker compose pull hsm-api 2>/dev/null || true
                    docker compose up -d --no-deps hsm-api
                    docker compose ps
                """
                echo "Deployed ${IMAGE_NAME}:${IMAGE_TAG}"
            }
        }
    }

    // ── Post actions ────────────────────────────────────────────────────────
    post {
        always {
            // 清理本地 Docker 悬空镜像，避免磁盘堆积
            sh "docker image prune -f --filter label=stage=deps || true"
            cleanWs()
        }
        success {
            echo "Pipeline succeeded for ${GIT_BRANCH} @ ${GIT_COMMIT[0..7]}"
        }
        failure {
            echo "Pipeline FAILED — check logs above"
            // 如需 Slack/Email 通知，在此替换：
            // slackSend channel: "#deploys", message: "HSM-LCR build FAILED: ${BUILD_URL}"
        }
    }
}
