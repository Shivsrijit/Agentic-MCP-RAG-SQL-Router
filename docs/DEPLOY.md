# Production Deployment Guide (AWS EC2 + S3 + Qdrant Cloud + Vercel)

## 1. AWS EC2 Setup
1. **Instance**: Ubuntu 24.04 LTS (`t3.small` or `t3.medium`, 2+ GB RAM).
2. **Swap file (important on 2 GB instances)**:
   ```bash
   sudo fallocate -l 2G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
   ```
3. **Security Group**:
   - Allow inbound **80 (HTTP)** and **443 (HTTPS)** from `0.0.0.0/0` (Caddy terminates TLS).
   - Restrict **22 (SSH)** strictly to your own IP address.
   - Keep `8000`, `8001`, `8002`, `5432`, `6379` **closed** to the public internet.
4. **DNS**: Point an `A` record for `api.yourdomain.com` to the EC2 public IP and set `API_DOMAIN=api.yourdomain.com` in `.env`.

## 2. AWS S3 Bucket & Least-Privilege IAM Policy
1. Create a private S3 bucket (e.g. `agentic-rag-sql-docs-prod`) with Block Public Access enabled.
2. Attach a minimal IAM policy restricted to that bucket only:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Effect": "Allow",
         "Action": ["s3:GetObject", "s3:PutObject", "s3:HeadObject", "s3:ListBucket"],
         "Resource": [
           "arn:aws:s3:::agentic-rag-sql-docs-prod",
           "arn:aws:s3:::agentic-rag-sql-docs-prod/*"
         ]
       }
     ]
   }
   ```
3. **AWS Budget Alert**: Create a monthly zero-spend or $5 AWS Budgets email alert before deploying.

## 3. Running the Production Stack on EC2
1. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, `EMBED_DIM`, `APP_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `STORAGE_BACKEND=s3`, `S3_BUCKET`, `AWS_REGION`, `ALLOWED_ORIGIN` (your Vercel URL), and `API_DOMAIN`.
2. Start services:
   ```bash
   docker compose --profile prod up -d --build
   ```
3. Seed Postgres and index the sample PDFs:
   ```bash
   docker compose exec backend python -m backend.db.seed
   docker compose exec backend python -m backend.ingestion.indexer docs/sample_pdfs/
   ```

## 4. Vercel Frontend Deployment
1. Import the repository in Vercel and set **Root Directory** to `frontend`.
2. Add **server-only** environment variables (never prefix with `NEXT_PUBLIC_`):
   - `BACKEND_URL=https://api.yourdomain.com`
   - `APP_API_KEY=<same APP_API_KEY as backend .env>`
3. Note on route timeouts: `frontend/src/app/api/chat/route.ts` sets `maxDuration = 60` (compatible with Vercel Pro; Hobby plans cap serverless functions at 10–60s depending on fluid compute settings).

## 5. GitHub Actions CI/CD Secrets
For automatic SSH deployment on push to `main`, set repository variable `ENABLE_AUTO_DEPLOY=true` and secrets `EC2_HOST`, `EC2_USER`, and `EC2_SSH_KEY`.
