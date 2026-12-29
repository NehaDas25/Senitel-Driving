# Azure infrastructure

Terraform layout for a small inference service:

- Resource group
- Azure Container Registry
- Log Analytics + Container Apps environment
- Storage account for logs
- Container App exposing port 8080

This is a starting sketch. Wire ACR credentials, push
`drive-sentinel:latest`, and point `var.image` at the pushed digest
before applying.

Never commit `terraform.tfstate` or subscription secrets.
