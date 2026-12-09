# Instruction Dataset Quality Audit — `data/instruction_dataset.jsonl`

- Pairs: **202**
- Response words (min / mean / max): 30 / 43.8 / 61
- Responses < 30 words: **0**
- Distinct instruction templates: 202; top-3 templates cover **2%** of pairs
- Templates used by > 20% of pairs: **0**
- Mean share of response 8-grams copied verbatim from corpus: **0%**; responses > 50% copied: **0 (0.0%)**
- Question types: {'procedural': 58, 'troubleshooting': 49, 'factual': 42, 'comparative': 32, 'conceptual': 21}
- Pairs per source: {'ubuntu_server_guide_clean.txt': 44, 'aws_ec2_userguide_clean.txt': 40, 'redhat_sysadmin_clean.txt': 36, 'postgresql_manual_clean.txt': 34, 'bash_manual_clean.txt': 28, 'gcc_manual_clean.txt': 20}
- Distinct corpus pages used for grounding: 303
- Duplicate instructions: 0

## Gates

| Gate | Result |
| :-- | :--: |
| min_30_words | PASS |
| no_template_over_20pct | PASS |
| no_lifted_responses | PASS |
| has_factual_procedural_comparative | PASS |
| no_duplicate_instructions | PASS |

## Top instruction templates

| Share | Template |
| --: | :-- |
| 0.5% | `when should i choose ... the chrony documentation?` |
| 0.5% | `the umask i set ... standard users' {S}?` |
| 0.5% | `after marking translatable strings ... spanish message catalog?` |
| 0.5% | `why does {S} answer ... that lookup order?` |
| 0.5% | `which {S} syntax sends ... forms is preferred?` |
| 0.5% | `from the aws cli, ... criteria are configured?` |
| 0.5% | `users on our server ... could cause that?` |
| 0.5% | `what practical difference is ... } in {S}?` |
| 0.5% | `we received a scheduled ... should we do?` |
| 0.5% | `using the cube extension, ... a chosen coordinate?` |

## Spot-check (15 random pairs)

**[9] (procedural, 51 words, 0% copied)** Using the cube extension, how do I quickly fetch the first few cubes sorted by a chosen coordinate?

> Use the ~> operator in ORDER BY with a GiST index, for example ORDER BY c ~> 1 with LIMIT 5 on a table's cube column returns rows by first coordinate ascending. For 2-D cubes ordered by the upper-right first coordinate descending, use ORDER BY c ~> 3 DESC LIMIT 5.

**[12] (comparative, 45 words, 5% copied)** What is the difference between rescue mode and emergency mode on a running RHEL 9 system?

> Rescue mode (systemctl rescue) mounts local file systems and starts essential services but leaves network interfaces inactive. Emergency mode (systemctl emergency) is more minimal: the root file system is mounted read-only, only a few essential services run, and other local file systems are not mounted.

**[14] (factual, 42 words, 0% copied)** Which data type should I choose when creating a Systems Manager parameter that stores an AMI ID for Amazon EC2 launches?

> Set the parameter's data type to aws:ec2:image when you create it in Parameter Store. That choice makes Systems Manager check, whenever the parameter is created or changed, that the stored value really is a valid AMI ID, so bad values get rejected.

**[18] (troubleshooting, 47 words, 0% copied)** My multipath blacklist and filters seem ignored after I edited /etc/multipath.conf on Ubuntu Server. What should I do?

> After every change to /etc/multipath.conf (or /etc/lvm.conf) the initrd should be rebuilt so the change is reflected at boot, which matters most when blacklists and filters are needed for stable storage. Also remember that overriding the defaults requires restarting the multipathd service after you edit the file.

**[22] (procedural, 37 words, 0% copied)** Where do I change the permissions that RHEL 9 gives to newly created users' home directories?

> As root, edit /etc/login.defs and set HOME_MODE (default 0700) to the octal mode you want. If HOME_MODE is not set, the UMASK value in the same file, 022 by default, is used for new home directories instead.

**[24] (factual, 38 words, 0% copied)** What command lists my current Readline key bindings in Bash, and is there a format I can paste into an inputrc file?

> Run bind -P to list the bindings in a readable form, or bind -p for a terser format that is suitable for placing directly in an inputrc file. Commands shown without a key sequence are unbound by default.

**[38] (factual, 48 words, 0% copied)** What does GCC's -faligned-new option do for C++ code, and when is it already on?

> It turns on C++17 support for new on types needing more alignment than plain ::operator new offers. A numeric form such as -faligned-new=32 states how many bytes of alignment that function provides, though most users can keep the alignof(std::max_align_t) default, and the flag is already enabled with -std=c++17.

**[54] (troubleshooting, 39 words, 0% copied)** On a RHEL 9 host whose routes are managed outside NetworkManager, chronyd's NTP servers stay offline even after the route comes up. What fixes this?

> The chrony dispatcher script may have set the servers offline while no route existed, and it does not run again later. Disable it by creating a symlink with ln -f -s /dev/null /etc/NetworkManager/dispatcher.d/20-chrony-onoffline so the servers always remain online.

**[82] (procedural, 30 words, 0% copied)** How can AD users on an Ubuntu SSSD client get a home directory created at first login?

> The realm tool does not configure pam_mkhomedir, so run sudo pam-auth-update --enable mkhomedir afterwards. After that, a first login creates a directory of the form /home/<user>@<domain>, such as /home/john@ad1.example.com, automatically.

**[93] (troubleshooting, 49 words, 0% copied)** The consumer's contextCSN is missing or differs from the provider's after setting up OpenLDAP replication on Ubuntu. Where do I look?

> Stop and find the cause before continuing: read the slapd entries in /var/log/syslog on the provider to see whether the consumer's authentication succeeded and its data requests returned without errors. Also confirm the consumer can bind to the provider as the replicator DN over START_TLS using ldapwhoami with -ZZ.

**[101] (comparative, 48 words, 0% copied)** In the RHEL 9 web console's Change System Time dialog there are three Set Time choices. When would I pick each one?

> Pick Manually to set the clock by hand with no NTP server involved. The NTP server option is the default and syncs with the preset servers, while the specific-servers option is meant only for syncing against one particular server whose DNS name or IP address you type in.

**[129] (troubleshooting, 53 words, 0% copied)** CREATE SUBSCRIPTION with copy_data = true and origin = NONE logged a WARNING about data origins. What does it mean and what should I check?

> The initial table copy comes straight from the publisher, so the true origin of rows can't be known, and if the publisher itself has subscriptions the data may come from further upstream. The warning is only a hint, so you must verify the origins, for instance with the query over pg_publication_tables and pg_subscription_rel.

**[137] (conceptual, 54 words, 0% copied)** On RHEL 9 I gave a user rwx with setfacl, yet after someone ran chmod g-w the user can only read the file. Why?

> On a file with an ACL, the group bits shown by ls -l and changed by chmod map to the ACL mask rather than to the owning group. Lowering the mask with chmod g-w therefore caps what every named user can effectively do, so the rwx ACL entry is cut down to read access.

**[149] (factual, 38 words, 0% copied)** What file mode and ownership does /etc/sssd/sssd.conf need on Ubuntu, and what happens otherwise?

> The file must be mode 0600 and owned by root:root; if not, the sssd service refuses to start. The same file turns on cache_credentials, which lets users still log in when the Active Directory server cannot be reached.

**[166] (troubleshooting, 34 words, 0% copied)** ALTER TABLE ... DROP COLUMN errors out in PostgreSQL because other objects depend on the column. What do I need to add?

> You must specify CASCADE whenever something outside the table depends on the column, such as foreign key references or views. Indexes and table constraints that involve the column are removed automatically without needing it.
