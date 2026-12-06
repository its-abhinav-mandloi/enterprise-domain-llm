# Instruction Dataset Quality Audit — `data/instruction_dataset.jsonl`

- Pairs: **581**
- Response words (min / mean / max): 20 / 94.6 / 154
- Responses < 30 words: **9**
- Distinct instruction templates: 106; top-3 templates cover **50%** of pairs
- Templates used by > 20% of pairs: **0**
- Mean share of response 8-grams copied verbatim from corpus: **93%**; responses > 50% copied: **574 (98.8%)**
- Question types: {'other': 284, 'conceptual': 122, 'factual': 118, 'procedural': 51, 'troubleshooting': 6}
- Pairs per source: {'postgresql_manual_clean.txt': 100, 'ubuntu_server_guide_clean.txt': 100, 'redhat_sysadmin_clean.txt': 100, 'gcc_manual_clean.txt': 100, 'aws_ec2_userguide_clean.txt': 100, 'bash_manual_clean.txt': 81}
- Distinct corpus pages used for grounding: not recorded (no 'pages' field)
- Duplicate instructions: 0

## Gates

| Gate | Result |
| :-- | :--: |
| min_30_words | FAIL |
| no_template_over_20pct | PASS |
| no_lifted_responses | FAIL |
| has_factual_procedural_comparative | FAIL |
| no_duplicate_instructions | PASS |

## Top instruction templates

| Share | Template |
| --: | :-- |
| 16.9% | `what should a system ... {t} in {S}?` |
| 16.7% | `provide an overview of {t} in {S}.` |
| 16.7% | `in {S}, how does {t} work?` |
| 16.0% | `explain {t} in {S} ... the official documentation.` |
| 5.9% | `in {S}, explain the ... the {X} option.` |
| 5.2% | `how is the {X} ... does it control?` |
| 4.1% | `what does the {S} ... option {X} do?` |
| 0.7% | `how should an administrator ... console in {S}?` |
| 0.5% | `explain the key steps ... line in {S}.` |
| 0.3% | `in {S}, what is ... of a user?` |

## Spot-check (15 random pairs)

**[38] (other, 97 words, 91% copied)** How is the `-Wno-inherited-variadic-ctor` flag used in GCC, and what behavior does it control?

> Suppress warnings about use of C++11 inheriting constructors when the base class inherited from has a C variadic constructor; the warning is on by default because the ellipsis is not inherited. -Wno-invalid-offsetof (C++ and Objective-C++ only) Suppress warnings from applying the offsetof macro to a non-POD type. According to the 2014 ISO C++ standard, applying offsetof to a non-standardlayout type is undefined. In existing C++ implementations, however, offsetof typically gives meaningful results. This flag is for users who are aware that they are writing nonportable code and who have deliberately chosen to ignore the warning about it.

**[49] (conceptual, 111 words, 74% copied)** Explain Quick temporary query logging in Ubuntu Server based on the official documentation.

> With the rndc tool, you can quickly turn query logging on and off, without restarting the service or changing the configuration file. To turn query logging on, run: sudo rndc querylog on Likewise, to turn it off, run: sudo rndc querylog o f f The logs will be sent to syslog and will show up in /var/log/syslog by default: Jan 20 19:40:50 new-n1 named [ 8 1 6 ] : received control channel command ' querylog on ' Jan 20 19:40:50 new-n1 named [ 8 1 6 ] : query logging i s now on Jan 20 19:40:57 new-n1 named [ 8 1 6 ] : @0x7f48ec101480 192.168.1.10#36139 ( ubuntu .

**[59] (procedural, 109 words, 93% copied)** In PostgreSQL 17, how can an IT engineer CREATE INDEX Progress Reporting?

> Whenever CREATE INDEX or REINDEX is running, the pg_stat_progress_create_index view will contain one row for each backend that is currently creating indexes. The tables below describe the information that will be reported and provide information about how to interpret it. Table 27.43. pg_stat_progress_create_index View Column Type Description pid integer Process ID of the backend creating indexes. datid oid

Monitoring Database Activity Column Type Description OID of the database to which this backend is connected. datname name Name of the database to which this backend is connected. relid oid OID of the table on which the index is being created. index_relid oid OID of the index being created or reindexed.

**[74] (factual, 41 words, 100% copied)** What should a system administrator know about Configuration Parameters in PostgreSQL 17?

> When running the tests against an existing installation, some non-default parameter settings could cause the tests to fail. For example, changing parameters such as enable_seqscan or enable_indexscan could cause plan changes that would affect the results of tests that use EXPLAIN.

**[88] (other, 117 words, 100% copied)** In Ubuntu Server, how does Consistent Multipath Device Names in a Cluster work?

> When the user_friendly_names configuration option is set to yes, the name of the multipath device is unique to a node, but it is not guaranteed to be the same on all nodes using the multipath device. Similarly, if you set the alias option for a device in the multipaths section of /etc/multipath.conf, the name is not automatically consistent across all nodes in the cluster. This should not cause any difficulties if you use LVM to create logical devices from the multipath device, but if you require that your multipath device names be consistent in every node it is recommended that you leave the user_friendly_names option set to no and that you not configure aliases for the devices.

**[96] (other, 71 words, 84% copied)** In Ubuntu Server, how does Ephemeral Containers work?

> While snapshots are useful for longer-term incremental development of images, ephemeral containers utilize snapshots for quick, single-use throwaway containers. Given a base container C1, you can start an ephemeral container using lxc-start -ephemeral -o C1 The container begins as a snapshot of C1. Instructions for logging into the container will be printed to the console. After shutdown, the ephemeral container will be destroyed. See the lxc-start-ephemeral manual page for more options.

**[154] (other, 117 words, 86% copied)** In AWS EC2, how does Allow users to connect to instances with specific tags work?

> Attribute-based access control (ABAC) is an authorization strategy that defines permissions based on tags that can be attached to users and AWS resources. You can use resource tags to control access to an instance. For more information about using tags to control access to your AWS resources, see Controlling access to AWS resources in the IAM User Guide. In the following example IAM policy, the ec2-instance-connect:SendSSHPublicKey action grants users permission to connect to any instance (indicated by the * wildcard in the resource ARN) on condition that the instance has a resource tag with key=tag-key and value=tag-value. The ec2:DescribeInstances action is specified to grant permission to users who will use the console to connect to your instances.

**[219] (factual, 117 words, 93% copied)** What should a system administrator know about Get started with managed instances in AWS EC2?

> To get started with managed instances, see the documentation for your preferred service provider:
• Automate cluster infrastructure with EKS Auto Mode in the Amazon EKS User Guide
• Amazon ECS managed instances in the Amazon ECS Developer Guide
• Deploy managed instances in the WorkSpaces Core Planning Guide
• Lambda managed instances in the Lambda Developer Guide
• Amazon EC2 Fast Launch in this guide Get started with managed instances

• Bedrock AgentCore runtime instances in the Amazon Bedrock AgentCore Developer Guide Use nested virtualization to run hypervisors in Amazon EC2 instances Nested virtualization allows you to run hypervisors such as Hyper-V and KVM inside virtual Amazon EC2 instances. Virtual EC2 instances are non-bare metal instances.

**[331] (other, 128 words, 100% copied)** In GNU Bash, how does Bash Builtin Commands work?

> This section describes builtin commands which are unique to or have been extended in Bash. Some of these commands are specified in the posix standard. alias alias [-p] [name[=value] ...] Without arguments or with the -p option, alias prints the list of aliases on the standard output in a form that allows them to be reused as input. If arguments are supplied, define an alias for each name whose value is given. If no value is given, print the name and value of the alias name. A trailing space in value causes the next word to be checked for alias substitution when the alias is expanded during command parsing. alias returns true unless a name is given (without a corresponding =value) for which no alias has been defined.

**[374] (other, 111 words, 100% copied)** In Red Hat Enterprise Linux 9, how does Introduction to users and groups work?

> The file is assigned separate read, write, and execute permissions for the owner, the group, and those outside that group. The file owner can be changed only by the root user. Access permissions to the file can be changed by both the root user and the file owner. A regular user can change group ownership of a file they own to a group of which they are a member of. Each user is associated with a unique numerical identification number called user ID (UID). Each group is associated with a group ID (GID). Users within a group share the same permissions to read, write, and execute files owned by that group.

**[404] (factual, 51 words, 82% copied)** What should a system administrator know about AArch64 Pragmas in GCC?

> The pragmas defined by the AArch64 target correspond to the AArch64 target function attributes. They can be specified as below: #pragma GCC target("string") where string can be any string accepted as an AArch64 target attribute. See Section 6.4.2.1 [AArch64 Attributes], page 657, for more details on the permissible values of string.

**[428] (other, 78 words, 100% copied)** How is the `-fmax-include-depth=depth` flag used in GCC, and what behavior does it control?

> Set the maximum depth of the nested #include. The default is 200. -fsearch-include-path[=kind] Look for input files on the #include path, not just the current directory. This is particularly useful with C++20 modules, for which both header units and module interface units need to be compiled directly: g++ -c -std=c++20 -fmodules -fsearch-include-path bits/stdc++.h bits/std.cc kind defaults to 'user', which looks on the #include "..." search path; you can also explicitly specify 'system' for the #include <...> search path.

**[444] (conceptual, 112 words, 100% copied)** Explain Bourne Shell Variables in GNU Bash based on the official documentation.

> Bash uses certain shell variables in the same way as the Bourne shell. In some cases, Bash assigns a default value to the variable. CDPATH A colon-separated list of directories used as a search path for the cd builtin command. HOME The current user's home directory; the default for the cd builtin command. The value of this variable is also used by tilde expansion (see Section 3.5.2 [Tilde Expansion], page 26). IFS A list of characters that separate fields; used when the shell splits words as part of expansion and by the read builtin to split lines into words. See Section 3.5.7 [Word Splitting], page 38, for a description of word splitting.

**[519] (conceptual, 83 words, 91% copied)** Explain Determining the Number of Elements of Arrays in GCC based on the official documentation.

> The keyword _Countof determines the number of elements of an array operand. Its syntax is similar to sizeof. The operand must be a parenthesized complete array type name or an expression of such a type. For example: int a[n]; _Countof (a); // returns n _Countof (int [7][3]); // returns 7

The result of this operator is an integer constant expression, unless the array has a variable number of elements. The operand is only evaluated if the array has a variable number of elements.

**[548] (other, 29 words, 100% copied)** Provide an overview of To force stop an instance in AWS EC2.

> Use the stop-instances command with the --force option. aws ec2 stop-instances \ --instance-ids i-1234567890abcdef0 \ --force To bypass the graceful OS shutdown during force stop, include the --skip-os-shutdown option.
