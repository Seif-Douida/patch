// PatchPulse runtime infrastructure, deployed by .github/workflows/infra.yml at resource-group scope.
// The resource group itself comes from infra/bootstrap/bootstrap.ps1 (ADR-016).
// $0 guard values are literals inside the modules on purpose: tests/infra/test_zero_cost_guards.py
// asserts them, and a parameterised guard value fails that test (ADR-017).
targetScope = 'resourceGroup'

@description('Region for everything except the Static Web App.')
param location string = resourceGroup().location

@description('SWA is offered in five regions and West Europe rejects new customers on this subscription (ADR-002). The location only hosts the unused managed API; static content is served globally.')
param staticWebAppLocation string = 'eastus2'

@description('Image for pp-api. infra.yml passes the image that is already running, so an infra deploy never rolls the app back.')
param apiImage string

@description('SQL admin password, from the GitHub environment secret SQL_ADMIN_PASSWORD.')
@secure()
param sqlAdminPassword string

@description('User principal name of the Entra user who becomes SQL Entra admin.')
param sqlEntraAdminLogin string

@description('Object id of that Entra user.')
param sqlEntraAdminObjectId string

@description('Public IPv4 address of the dev machine, allowed through the SQL firewall.')
param devIpAddress string

@description('Image for pp-nightly and pp-migrate. infra.yml passes the image the jobs already run, like apiImage.')
param jobsImage string

@description('Password of the pp_writer database user, from the GitHub environment secret SQL_WRITER_PASSWORD. pp-migrate sets it; pp-nightly logs in with it.')
@secure()
param sqlWriterPassword string

@description('HMAC salt for author hashes, from the secret AUTHOR_HASH_SALT. Never rotated: a new salt makes every reviewer look new.')
@secure()
param authorHashSalt string

@description('App ID of the GitHub App that publishes site-data (ADR-018), from the variable PP_GITHUB_APP_ID.')
param githubAppId string

@description('Private key of that app, from the secret PP_GITHUB_APP_PRIVATE_KEY. It reaches only pp-nightly, as a Container Apps secret.')
@secure()
param githubAppPrivateKey string

@description('URL of the free Qdrant cluster (Phase 3), from the secret PP_QDRANT_URL. Secret too: with the key, it is the only door to the cluster. It reaches pp-nightly and pp-api (Phase 5), as a Container Apps secret.')
@secure()
param qdrantUrl string

@description('Read-write API key of that cluster, from the secret PP_QDRANT_API_KEY. It reaches pp-nightly only (its index stage writes the review index), as a Container Apps secret.')
@secure()
param qdrantApiKey string

@description('Restricted API key of that cluster for pp-api (Phase 5 review, I4), from the secret PP_QDRANT_ASK_API_KEY: it reads the review collection and reads and writes ask_limits only, since pp-api is public.')
@secure()
param qdrantAskApiKey string

@description('Free-tier Gemini API key for the agent (Phase 5), from the secret PP_GEMINI_API_KEY. It reaches pp-nightly and pp-api, as a Container Apps secret. Billing stays off on its Google project.')
@secure()
param geminiApiKey string

@description('Langfuse public key for the agent traces (Phase 5), from the secret PP_LANGFUSE_PUBLIC_KEY. It reaches pp-nightly and pp-api, as a Container Apps secret.')
@secure()
param langfusePublicKey string

@description('Langfuse secret key, from the secret PP_LANGFUSE_SECRET_KEY. It reaches pp-nightly and pp-api, as a Container Apps secret. The project is on the free Hobby plan.')
@secure()
param langfuseSecretKey string

@description('Address (/v1) of the friend\'s Gemma 4 31B server (ADR-020, amended 19 Nov), from the secret PP_LLM_SERVER_URL. Secret like its key. It reaches pp-nightly only (the spot-check and the online judge), as a Container Apps secret. No billing relationship: nothing in Azure.')
@secure()
param llmServerUrl string

@description('API key of that server, from the secret PP_LLM_SERVER_KEY. It reaches pp-nightly only, as a Container Apps secret.')
@secure()
param llmServerKey string

@description('DagsHub\'s MLflow tracking URI for pp-retrain (Phase 7), from the variable MLFLOW_TRACKING_URI (the one deploy.yml downloads the champion from).')
param mlflowTrackingUri string

@description('DagsHub user the token belongs to, from the variable MLFLOW_TRACKING_USERNAME.')
param mlflowTrackingUsername string

@description('DagsHub token with write access, from the secret DAGSHUB_TOKEN. It reaches pp-retrain only, as a Container Apps secret: the challenger\'s runs and registration (design D5).')
@secure()
param dagshubToken string

@description('Address the backup cost alert emails (ADR-017 option B), from the secret ALERT_EMAIL. Secure only to keep it out of the public repo and logs.')
@secure()
param alertEmail string

var tags = {
  project: 'patchpulse'
  managedBy: 'bicep'
}

module monitoring 'modules/monitoring.bicep' = {
  name: 'monitoring'
  params: {
    location: location
    tags: tags
  }
}

module web 'modules/web.bicep' = {
  name: 'web'
  params: {
    location: staticWebAppLocation
    tags: tags
  }
}

module containerApps 'modules/containerapps.bicep' = {
  name: 'containerapps'
  params: {
    location: location
    tags: tags
    logAnalyticsWorkspaceName: monitoring.outputs.logAnalyticsWorkspaceName
    appInsightsName: monitoring.outputs.appInsightsName
    apiImage: apiImage
    // The site's custom domain, pp-web's default (web.bicep), so browsers only call from there.
    allowedOrigin: 'https://patchpulse.seifdouida.me'
    geminiApiKey: geminiApiKey
    qdrantUrl: qdrantUrl
    qdrantAskApiKey: qdrantAskApiKey
    langfusePublicKey: langfusePublicKey
    langfuseSecretKey: langfuseSecretKey
  }
}

module sql 'modules/sql.bicep' = {
  name: 'sql'
  params: {
    location: location
    tags: tags
    adminPassword: sqlAdminPassword
    entraAdminLogin: sqlEntraAdminLogin
    entraAdminObjectId: sqlEntraAdminObjectId
    devIpAddress: devIpAddress
  }
}

module jobs 'modules/jobs.bicep' = {
  name: 'jobs'
  params: {
    location: location
    tags: tags
    environmentId: containerApps.outputs.environmentId
    jobsImage: jobsImage
    sqlServerFqdn: sql.outputs.serverFqdn
    sqlDatabaseName: sql.outputs.databaseName
    sqlAdminLogin: sql.outputs.adminLogin
    sqlAdminPassword: sqlAdminPassword
    sqlWriterPassword: sqlWriterPassword
    authorHashSalt: authorHashSalt
    githubAppId: githubAppId
    githubAppPrivateKey: githubAppPrivateKey
    qdrantUrl: qdrantUrl
    qdrantApiKey: qdrantApiKey
    geminiApiKey: geminiApiKey
    langfusePublicKey: langfusePublicKey
    langfuseSecretKey: langfuseSecretKey
    llmServerUrl: llmServerUrl
    llmServerKey: llmServerKey
    mlflowTrackingUri: mlflowTrackingUri
    mlflowTrackingUsername: mlflowTrackingUsername
    dagshubToken: dagshubToken
  }
}

module alerts 'modules/alerts.bicep' = {
  name: 'alerts'
  params: {
    tags: tags
    apiId: containerApps.outputs.apiId
    alertEmail: alertEmail
  }
}

output apiUrl string = 'https://${containerApps.outputs.apiFqdn}'
output staticWebAppHostname string = web.outputs.defaultHostname
output sqlServerFqdn string = sql.outputs.serverFqdn
output appInsightsName string = monitoring.outputs.appInsightsName
