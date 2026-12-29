# AWS Deployment Guide (ECR + ECS / EC2)

1. **Build and push the image to Amazon ECR:**
   ```bash
   aws ecr create-repository --repository-name purchase-intent-xai
   aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com
   docker build -f docker/Dockerfile -t purchase-intent-xai:latest .
   docker tag purchase-intent-xai:latest <ACCOUNT_ID>[.dkr.ecr.ap-south-1.amazonaws.com/purchase-intent-xai:latest](https://.dkr.ecr.ap-south-1.amazonaws.com/purchase-intent-xai:latest)
   docker push <ACCOUNT_ID>[.dkr.ecr.ap-south-1.amazonaws.com/purchase-intent-xai:latest](https://.dkr.ecr.ap-south-1.amazonaws.com/purchase-intent-xai:latest)