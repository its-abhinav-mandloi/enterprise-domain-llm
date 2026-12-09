# B1 spot-check sheet (15 random pairs, seed 42)

For each pair, read the answer against the source lines, then fill in the verdict.
**Grounded?** = every fact is in the source. **Correct?** = it answers the question. **Own words?** = paraphrased, not copied. **Action** = keep / edit / drop.

To edit or drop a pair, change `data/generation/raw/<window>.json`, then run `python scripts/build_instruction_dataset.py` and `python scripts/audit_instruction_dataset.py data/instruction_dataset.jsonl --out results/dataset_quality/new_dataset_audit`.

Page numbers in `data/generation/prompts/*.txt` are window page ids from before the final corpus refinement; the `pages` field in the dataset is remapped to the final corpus.

## 1. Using the cube extension, how do I quickly fetch the first few cubes sorted by a chosen coordinate?

*procedural* · `postgresql_manual_clean.txt` · window `postgresql_manual_p2835` · dataset row 9

**Answer:** Use the ~> operator in ORDER BY with a GiST index, for example ORDER BY c ~> 1 with LIMIT 5 on a table's cube column returns rows by first coordinate ascending. For 2-D cubes ordered by the upper-right first coordinate descending, use ORDER BY c ~> 3 DESC LIMIT 5.

**Closest source lines:**

> selected coordinate. For example, to get the first few cubes ordered by the first coordinate (lower left
> And to get 2-D cubes ordered by the first coordinate of the upper right corner descending:
> The cube module also provides a GiST index operator class for cube values. A cube GiST index

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 2. What is the difference between rescue mode and emergency mode on a running RHEL 9 system?

*comparative* · `redhat_sysadmin_clean.txt` · window `redhat_sysadmin_p0084` · dataset row 12

**Answer:** Rescue mode (systemctl rescue) mounts local file systems and starts essential services but leaves network interfaces inactive. Emergency mode (systemctl emergency) is more minimal: the root file system is mounted read-only, only a few essential services run, and other local file systems are not mounted.

**Closest source lines:**

> In rescue mode, the system mounts local file systems and starts essential services, but it does not
> environment. The system mounts the root file system as read-only and starts only a few essential
> services. It does not mount other local file systems or activate network interfaces.

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 3. Which data type should I choose when creating a Systems Manager parameter that stores an AMI ID for Amazon EC2 launches?

*factual* · `aws_ec2_userguide_clean.txt` · window `aws_ec2_userguide_p0052` · dataset row 14

**Answer:** Set the parameter's data type to aws:ec2:image when you create it in Parameter Store. That choice makes Systems Manager check, whenever the parameter is created or changed, that the stored value really is a valid AMI ID, so bad values get rejected.

**Closest source lines:**

> each time. Using a Systems Manager parameter for your AMI makes it easier for them to select the
> can either select an AMI from the list, or you can select an AWS Systems Manager parameter that
> you can specify the Systems Manager parameter instead of the AMI ID.

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 4. My multipath blacklist and filters seem ignored after I edited /etc/multipath.conf on Ubuntu Server. What should I do?

*troubleshooting* · `ubuntu_server_guide_clean.txt` · window `ubuntu_server_guide_p0028` · dataset row 18

**Answer:** After every change to /etc/multipath.conf (or /etc/lvm.conf) the initrd should be rebuilt so the change is reflected at boot, which matters most when blacklists and filters are needed for stable storage. Also remember that overriding the defaults requires restarting the multipathd service after you edit the file.

**Closest source lines:**

> Every time either /etc/lvm.conf or /etc/multipath.conf is updated, the initrd should be rebuilt
> to reflect these changes. This is imperative when blacklists and filters are necessary to maintain
> restarting the multipathd service.

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 5. Where do I change the permissions that RHEL 9 gives to newly created users' home directories?

*procedural* · `redhat_sysadmin_clean.txt` · window `redhat_sysadmin_p0074` · dataset row 22

**Answer:** As root, edit /etc/login.defs and set HOME_MODE (default 0700) to the octal mode you want. If HOME_MODE is not set, the UMASK value in the same file, 022 by default, is used for new home directories instead.

**Closest source lines:**

> Replace the default octal value (0700) with another octal value. The selected mode will be used
> 4. If HOME_MODE is not set, modify the UMASK to set the mode for the newly created home
> Replace the default octal value (022) with another octal value. See User file-creation mode

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 6. What command lists my current Readline key bindings in Bash, and is there a format I can paste into an inputrc file?

*factual* · `bash_manual_clean.txt` · window `bash_manual_p0152` · dataset row 24

**Answer:** Run bind -P to list the bindings in a readable form, or bind -p for a terser format that is suitable for placing directly in an inputrc file. Commands shown without a key sequence are unbound by default.

**Closest source lines:**

> list your key bindings by executing bind -P or, for a more terse format, suitable for an
> an accompanying key sequence are unbound by default.
> inputrc file, bind -p. (See Section 4.2 [Bash Builtins], page 61.) Command names without

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 7. What does GCC's -faligned-new option do for C++ code, and when is it already on?

*factual* · `gcc_manual_clean.txt` · window `gcc_manual_p0065` · dataset row 38

**Answer:** It turns on C++17 support for new on types needing more alignment than plain ::operator new offers. A numeric form such as -faligned-new=32 states how many bytes of alignment that function provides, though most users can keep the alignof(std::max_align_t) default, and the flag is already enabled with -std=c++17.

**Closest source lines:**

> This flag is enabled by default for -std=c++17.
> Enable support for C++17 new of types that require more alignment than
> void* ::operator new(std::size_t) provides. A numeric argument such as

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 8. On a RHEL 9 host whose routes are managed outside NetworkManager, chronyd's NTP servers stay offline even after the route comes up. What fixes this?

*troubleshooting* · `redhat_sysadmin_clean.txt` · window `redhat_sysadmin_p0095` · dataset row 54

**Answer:** The chrony dispatcher script may have set the servers offline while no route existed, and it does not run again later. Disable it by creating a symlink with ln -f -s /dev/null /etc/NetworkManager/dispatcher.d/20-chrony-onoffline so the servers always remain online.

**Closest source lines:**

> 1. The dispatcher script might run when no route to the NTP servers exists, causing the NTP
> 2. If you establish the route later, the script does not run again by default, and the NTP servers
> To disable the chrony dispatcher script, create a symlink to /dev/null:

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 9. How can AD users on an Ubuntu SSSD client get a home directory created at first login?

*procedural* · `ubuntu_server_guide_clean.txt` · window `ubuntu_server_guide_p0226` · dataset row 82

**Answer:** The realm tool does not configure pam_mkhomedir, so run sudo pam-auth-update --enable mkhomedir afterwards. After that, a first login creates a directory of the form /home/<user>@<domain>, such as /home/john@ad1.example.com, automatically.

**Closest source lines:**

> To login with an Active Directory user for the first time, follow these steps:
> • home directory: it’s by default /home/<user>@<domain>. For example, the AD user john will have
> a home directory of /home/john@ad1.example.com

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 10. The consumer's contextCSN is missing or differs from the provider's after setting up OpenLDAP replication on Ubuntu. Where do I look?

*troubleshooting* · `ubuntu_server_guide_clean.txt` · window `ubuntu_server_guide_p0201` · dataset row 93

**Answer:** Stop and find the cause before continuing: read the slapd entries in /var/log/syslog on the provider to see whether the consumer's authentication succeeded and its data requests returned without errors. Also confirm the consumer can bind to the provider as the replicator DN over START_TLS using ldapwhoami with -ZZ.

**Closest source lines:**

> the issue before continuing. Try checking the slapd entries in /var/log/syslog in the provider to see if the
> consumer’s authentication requests were successful or its requests to retrieve data return no errors.
> particular, verify that you can connect to the provider from the consumer as the replicator binddn using

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 11. In the RHEL 9 web console's Change System Time dialog there are three Set Time choices. When would I pick each one?

*comparative* · `redhat_sysadmin_clean.txt` · window `redhat_sysadmin_p0024` · dataset row 101

**Answer:** Pick Manually to set the clock by hand with no NTP server involved. The NTP server option is the default and syncs with the preset servers, while the specific-servers option is meant only for syncing against one particular server whose DNS name or IP address you type in.

**Closest source lines:**

> Use this option if you need to set the time manually, without an NTP server.
> This is a default option, which synchronizes time automatically with the preset NTP servers.
> You can set a time zone and synchronize the system time with a Network Time Protocol (NTP) server in

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 12. CREATE SUBSCRIPTION with copy_data = true and origin = NONE logged a WARNING about data origins. What does it mean and what should I check?

*troubleshooting* · `postgresql_manual_clean.txt` · window `postgresql_manual_p1851` · dataset row 129

**Answer:** The initial table copy comes straight from the publisher, so the true origin of rows can't be known, and if the publisher itself has subscriptions the data may come from further upstream. The warning is only a hint, so you must verify the origins, for instance with the query over pg_publication_tables and pg_subscription_rel.

**Closest source lines:**

> origin of that data is not possible. If the publisher also has subscriptions then the copied table data
> the initial sync table data is copied directly from the publisher, meaning that knowledge of the true
> might have originated from further upstream. This scenario is detected and a WARNING is logged to

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 13. On RHEL 9 I gave a user rwx with setfacl, yet after someone ran chmod g-w the user can only read the file. Why?

*conceptual* · `redhat_sysadmin_clean.txt` · window `redhat_sysadmin_p0067` · dataset row 137

**Answer:** On a file with an ACL, the group bits shown by ls -l and changed by chmod map to the ACL mask rather than to the owning group. Lowering the mask with chmod g-w therefore caps what every named user can effectively do, so the rwx ACL entry is cut down to read access.

**Closest source lines:**

> b. If no mask entry exists, the group bits correspond to the permissions of the owning group.
> a. If an ACL mask entry exists, the group bits correspond to the mask permissions.
> If no ACL mask exists: chmod modifies the permissions of the owning group, as it does on

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 14. What file mode and ownership does /etc/sssd/sssd.conf need on Ubuntu, and what happens otherwise?

*factual* · `ubuntu_server_guide_clean.txt` · window `ubuntu_server_guide_p0226` · dataset row 149

**Answer:** The file must be mode 0600 and owned by root:root; if not, the sssd service refuses to start. The same file turns on cache_credentials, which lets users still log in when the Active Directory server cannot be reached.

**Closest source lines:**

> Something very important to remember is that this file must have permissions 0600 and ownership
> root:root, or else sssd won’t start!
> To login with an Active Directory user for the first time, follow these steps:

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## 15. ALTER TABLE ... DROP COLUMN errors out in PostgreSQL because other objects depend on the column. What do I need to add?

*troubleshooting* · `postgresql_manual_clean.txt` · window `postgresql_manual_p1681` · dataset row 166

**Answer:** You must specify CASCADE whenever something outside the table depends on the column, such as foreign key references or views. Indexes and table constraints that involve the column are removed automatically without needing it.

**Closest source lines:**

> column. You will need to say CASCADE if anything outside the table depends on the column, for
> example, foreign key references or views. If IF EXISTS is specified and the column does not
> This form drops a column from a table. Indexes and table constraints involving the column will be

**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____

## Summary (paste into the B1 ✍️ cell)

| # | Type | Source | Grounded? | Correct? | Own words? | Action |
| --: | :-- | :-- | :-: | :-: | :-: | :-- |
| 1 | procedural | postgresql_manual | ☐ | ☐ | ☐ | |
| 2 | comparative | redhat_sysadmin | ☐ | ☐ | ☐ | |
| 3 | factual | aws_ec2_userguide | ☐ | ☐ | ☐ | |
| 4 | troubleshooting | ubuntu_server_guide | ☐ | ☐ | ☐ | |
| 5 | procedural | redhat_sysadmin | ☐ | ☐ | ☐ | |
| 6 | factual | bash_manual | ☐ | ☐ | ☐ | |
| 7 | factual | gcc_manual | ☐ | ☐ | ☐ | |
| 8 | troubleshooting | redhat_sysadmin | ☐ | ☐ | ☐ | |
| 9 | procedural | ubuntu_server_guide | ☐ | ☐ | ☐ | |
| 10 | troubleshooting | ubuntu_server_guide | ☐ | ☐ | ☐ | |
| 11 | comparative | redhat_sysadmin | ☐ | ☐ | ☐ | |
| 12 | troubleshooting | postgresql_manual | ☐ | ☐ | ☐ | |
| 13 | conceptual | redhat_sysadmin | ☐ | ☐ | ☐ | |
| 14 | factual | ubuntu_server_guide | ☐ | ☐ | ☐ | |
| 15 | troubleshooting | postgresql_manual | ☐ | ☐ | ☐ | |

Pairs edited: __ · dropped: __ · reason: ____
