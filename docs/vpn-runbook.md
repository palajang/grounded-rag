# VPN runbook

## Connecting

Install the WireGuard client from the software portal and import the profile that IT emails you. Profiles are personal and must never be shared.

## Error codes

### ERR-4012

ERR-4012 means the device certificate has expired. Open the software portal, choose Renew certificate, and restart the client. Renewal takes about 2 minutes.

### ERR-4021

ERR-4021 means the account is locked after 5 failed sign-in attempts. Wait 15 minutes or ask the IT service desk to unlock it.

### ERR-4102

ERR-4102 means the client version is out of date. Install the newest version from the software portal and connect again.

## Slow connections

If the tunnel is connected but slow, switch from the Frankfurt gateway to the Dublin gateway. Video calls are routed outside the tunnel, so poor call quality is not caused by the VPN.
