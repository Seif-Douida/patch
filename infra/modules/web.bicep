// Static Web App on the Free plan. It stays empty until Phase 1 (publish-site.yml) deploys the dashboard.
// Its custom domain, patchpulse.seifdouida.me (a CNAME to the generated hostname), was added in the
// portal and set as the default, so the generated address redirects to it. Both live outside this
// template: "set default" is portal-only, and infra deploys are incremental, so they survive.
param location string
param tags object

resource site 'Microsoft.Web/staticSites@2024-11-01' = {
  name: 'pp-web'
  location: location
  tags: tags
  sku: {
    name: 'Free'
    tier: 'Free'
  }
  properties: {}
}

output defaultHostname string = site.properties.defaultHostname
