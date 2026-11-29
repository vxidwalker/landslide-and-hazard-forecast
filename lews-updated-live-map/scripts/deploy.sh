#!/bin/bash
echo "Deploying Landslide Early Warning System..."
docker-compose up --build -d
echo "✅ Deployment complete!"