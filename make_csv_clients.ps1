# Builds the 13 FLAD clients of the paper (Table 3) from the CIC-DDoS2019 CSV files.
#
# One client per attack, in the paper's order. Each client keeps ALL the benign rows of its
# source file and an equal number of randomly sampled attack rows ("natural sizes"): the paper's
# doubling of client sizes cannot be reproduced because the CSV files contain few benign rows.
# Sources: day 1 (01-12) for all the attacks, except
#   - Portmap: only recorded on day 2 (03-11)
#   - UDPLag:  day 2, so that it does not share benign rows with WebDDoS (both are in day-1 UDPLag.csv)
#   - Syn:     day 2, which has 35,790 benign rows (day 1 has only 392)
# --attack_label keeps only the client's own attack: several files contain other attacks too.
#
# Usage (from the repository folder):
#   .\make_csv_clients.ps1 -DataRoot "C:\Users\User\Desktop\New folder" -Output csv_clients -Seed 0

param(
    [string]$DataRoot = "C:\Users\User\Desktop\New folder",
    [string]$Output = "csv_clients",
    [int]$Seed = 0,
    [switch]$Dedup   # remove rows with identical features before balancing/splitting (no test row copies a training row)
)

$d1 = Join-Path $DataRoot "CSV-01-12\01-12"
$d2 = Join-Path $DataRoot "CSV-03-11\03-11"

$clients = @(
    @("WebDDoS", "$d1\UDPLag.csv",        "WebDDoS"),
    @("LDAP",    "$d1\DrDoS_LDAP.csv",    "DrDoS_LDAP"),
    @("Portmap", "$d2\Portmap.csv",       "Portmap"),
    @("DNS",     "$d1\DrDoS_DNS.csv",     "DrDoS_DNS"),
    @("UDPLag",  "$d2\UDPLag.csv",        "UDPLag"),
    @("NTP",     "$d1\DrDoS_NTP.csv",     "DrDoS_NTP"),
    @("SNMP",    "$d1\DrDoS_SNMP.csv",    "DrDoS_SNMP"),
    @("SSDP",    "$d1\DrDoS_SSDP.csv",    "DrDoS_SSDP"),
    @("Syn",     "$d2\Syn.csv",           "Syn"),
    @("TFTP",    "$d1\TFTP.csv",          "TFTP"),
    @("UDP",     "$d1\DrDoS_UDP.csv",     "DrDoS_UDP"),
    @("NetBIOS", "$d1\DrDoS_NetBIOS.csv", "DrDoS_NetBIOS"),
    @("MSSQL",   "$d1\DrDoS_MSSQL.csv",   "DrDoS_MSSQL")
)

# 40,000 rows per class is more than the benign rows of any file (max 35,790), so every client keeps all its
# benign rows. -Dedup uses the same value and the same seed, so it starts from exactly the same random sample
# as the version with duplicates and only removes the duplicated rows (one controlled change).
$arguments = @("prepare_csv_clients.py", "-o", $Output, "-S", $Seed, "--max_per_class", 40000)
if ($Dedup) { $arguments += "--dedup" }
foreach ($c in $clients) {
    $arguments += @("--client", "$($c[0])=$($c[1])", "--attack_label", "$($c[0])=$($c[2])")
}

& "$PSScriptRoot\.venv\Scripts\python.exe" @arguments
