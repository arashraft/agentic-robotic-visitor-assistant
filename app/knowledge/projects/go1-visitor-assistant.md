---
id: projects-go1-visitor-assistant
title: Unitree Go1 visitor assistant
kind: project
source: user:Go1-visitor-assistant:2026-10-09
reviewed: '2026-10-09'
status: approved
aliases:
- Go1
---

## This Go1 visitor-assistant demo
> level: profile or policy
> locator: This Go1 visitor-assistant demo
> contacts: arash
> expires: 2027-04-07

Arash is the technical contact for this demo’s Go1 navigation, ZED perception, person recognition, and visitor-assistant integration. The robot is intended to answer supported lab questions and seek a relevant available supervisor when the knowledge base is insufficient. The notes contain no measured reliability, speed or accuracy results.

## Requesting help from the visitor assistant
> level: profile or policy
> locator: Requesting help from the visitor assistant
> expires: 2027-04-07

The agreed interaction design is to request initial assistance by showing a hand. The first confirmed request is served first. Returning with a supervisor’s answer uses the visitor’s saved appearance identity and does not require another gesture.

## Recognition and enrollment policy
> level: profile or policy
> locator: Recognition and enrollment policy
> contacts: arash
> expires: 2027-04-07

Person detection can remain active, but idle visitor waiting does not require generating embeddings for everyone. The selected visitor is compared and enrolled as needed. Finding a known visitor or supervisor requires candidate comparisons against the target identity; these comparisons do not create new people. Ambiguous matches require more evidence.

## Supervisor availability is live information
> level: profile or policy
> locator: Supervisor availability is live information
> expires: 2027-04-07

The two-supervisor roster stores available, busy, unavailable or unknown separately from expertise. Enrollment confirms identity and presence for the current run. Losing camera visibility does not itself mark a supervisor absent. Search failures can skip that supervisor for the current question without rewriting their declared availability.


## Relationship to the custom quadruped
> source: user:Arash:visitor-assistant-project
> reviewed: 2026-11-05
> level: operator_reported_project_information
> contacts: arash

The lab uses a Unitree Go1 platform for visitor interaction, perception and supervisor-consultation work. The Go1 is separate from the custom Lunabotics excavation quadruped. Research goals include helping visitors obtain lab information and seeking human guidance when needed. This source describes the research application, not live robot readiness, current supervisor availability or permission to move. Those states come from the running system.
