<#
.SYNOPSIS
    Build the DocuQuery image in Azure Container Registry (ACR) and redeploy the
    Azure App Service (Web App for Containers) that runs it.

.DESCRIPTION
    Automates the "ACR build + webhook" flow:
      1. `az acr build` builds the image from this directory inside Azure.
      2. `az webapp deployment container config --enable-cd true` enables App
         Service continuous deployment, which registers an ACR webhook that
         redeploys the Web App whenever a new image is pushed.
      3. That CI/CD URL is pinged so the running Web App pulls the new image now.

    For fully automatic rebuilds on every Git push, register the ACR Task once
    (see azure/acr-task.yaml). With continuous deployment enabled in step 2, the
    Web App redeploys by itself whenever the task pushes a new image.

.PARAMETER ResourceGroup
    Resource group that contains the App Service.

.PARAMETER Registry
    Azure Container Registry name (without the .azurecr.io suffix).

.PARAMETER WebApp
    App Service (Web App) name.

.PARAMETER Image
    Image repository name. Defaults to "docuquery".

.PARAMETER Tag
    Image tag to build and deploy. Defaults to "latest".

.EXAMPLE
    ./azure/deploy.ps1 -ResourceGroup rg-docuquery -Registry docuqueryacr -WebApp docuquery-app
#>
param(
    [Parameter(Mandatory = $true)][string]$ResourceGroup,
    [Parameter(Mandatory = $true)][string]$Registry,
    [Parameter(Mandatory = $true)][string]$WebApp,
    [string]$Image = "docuquery",
    [string]$Tag = "latest"
)

$ErrorActionPreference = "Stop"

$imageRef = "{0}.azurecr.io/{1}:{2}" -f $Registry, $Image, $Tag

Write-Host "Building $imageRef with ACR (this runs the Docker build inside Azure)..."
az acr build --registry $Registry --image "$Image`:$Tag" .
if ($LASTEXITCODE -ne 0) { throw "az acr build failed." }

Write-Host "Enabling App Service continuous deployment (registers the ACR webhook)..."
$ciCdUrl = az webapp deployment container config `
    --resource-group $ResourceGroup `
    --name $WebApp `
    --enable-cd true `
    --query CI_CD_URL -o tsv
if ($LASTEXITCODE -ne 0 -or -not $ciCdUrl) {
    throw "Could not configure the App Service deployment webhook."
}

Write-Host "Triggering the deployment webhook so the Web App pulls the new image..."
Invoke-RestMethod -Method Post -Uri $ciCdUrl | Out-Null

Write-Host "Deployed $imageRef. https://$WebApp.azurewebsites.net will restart shortly."
