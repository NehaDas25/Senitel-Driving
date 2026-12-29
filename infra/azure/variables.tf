variable "prefix" {
  type    = string
  default = "drivesentinel"
}

variable "location" {
  type    = string
  default = "eastus"
}

variable "resource_group_name" {
  type    = string
  default = "rg-drivesentinel"
}

variable "acr_name" {
  type        = string
  description = "Globally unique ACR name (alphanumeric)."
  default     = "drivesentinelacr"
}

variable "storage_account_name" {
  type    = string
  default = "drivesentinellogs"
}

variable "image" {
  type        = string
  description = "Full image reference, e.g. myacr.azurecr.io/drive-sentinel:latest"
  default     = "drivesentinelacr.azurecr.io/drive-sentinel:latest"
}
