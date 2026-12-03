# Deployment (AWS App Runner)

The service is a container, so it runs the same locally and in the cloud. This
describes deploying it to AWS App Runner, the simplest way to run a container on
AWS. The image uses the `mock` LLM backend by default, so it runs on a small,
cheap instance with no GPU.

## 1. Run it locally first

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --reload
# open http://127.0.0.1:8000/docs
```

Or with Docker:

```bash
docker build -t bmw-intel-api .
docker run -p 8000:8000 bmw-intel-api
```

## 2. One-time AWS setup

1. Create an **ECR repository** (the private image registry):
   ```bash
   aws ecr create-repository --repository-name bmw-intel-api
   ```
2. Create an **IAM user** (or role) with permission to push to ECR, and note its
   access key and secret.
3. Add these as **GitHub repository secrets** (Settings - Secrets and variables - Actions):
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`
   - `AWS_REGION` (e.g. `eu-central-1`, Frankfurt)
   - `ECR_REPOSITORY` (e.g. `bmw-intel-api`)

## 3. First image

Trigger the **Deploy to AWS** workflow manually (Actions tab - Deploy to AWS - Run
workflow). It builds the image and pushes it to ECR.

## 4. Create the App Runner service

In the AWS console, App Runner - Create service:
- Source: **Container registry - Amazon ECR**, pick the `bmw-intel-api:latest` image.
- Deployment trigger: **Automatic** (redeploys whenever `:latest` changes).
- Port: **8000**.
- Environment variable: `LLM_BACKEND=mock`.
- Smallest CPU/memory is enough for the mock backend.

App Runner gives you a public HTTPS URL. Visit `/docs` on it for the interactive API.

## 5. After that

Every later deploy is automatic: the Deploy workflow pushes a new `:latest`
image and App Runner rolls it out.

## Cost note

App Runner is not free. For a portfolio, deploy it, capture the live URL and a
screenshot, then **pause or delete the service** to avoid ongoing charges. The
Frankfurt region (`eu-central-1`) keeps data in Germany.
