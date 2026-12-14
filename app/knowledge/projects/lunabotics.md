---
id: projects-lunabotics
title: 'UCF Lunabotics: custom excavation quadruped'
kind: project
source: 'Arash: custom quadruped and robotics project brief, September 26, 2026; Arash:
  Lunabotics excavation project and advisory role, October 26, 2026; Arash: Lunabotics
  design connection and evolving status, November 5, 2026'
reviewed: '2026-11-05'
status: approved
aliases:
- Lunabotics
---

## UCF Lunabotics custom quadruped: project overview
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

The lab is developing a custom quadruped for the UCF Lunabotics effort, with excavation as a stated application and NASA Lunabotics participation as a project milestone. The work combines the physical robot, locomotion and control, software integration, and an intelligent autonomy layer. The design is still evolving; this describes an engineering development project rather than a completed competition deployment.

Limits of this source: competition registration; competition edition; completed hardware validation; mass; payload.

## Lunabotics quadruped: excavation objective
> source: Arash: Lunabotics excavation project and advisory role, October 26, 2026
> reviewed: 2026-10-26
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-04-24

The intended application is an excavating quadruped: the project is developing a legged robot for excavation-related work. The available project statements establish that objective but do not specify the excavation tool, material-handling mechanism, digging depth, throughput or payload. Those details need confirmation from the project team.

Limits of this source: excavation mechanism; digging depth; excavation throughput; payload; demonstrated excavation.

## Lunabotics and the broader cooperative-robotics research direction
> source: Arash: custom quadruped and robotics project brief, September 26, 2026; Arash: Lunabotics excavation project and advisory role, October 26, 2026
> reviewed: 2026-10-26
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-04-24

The custom quadruped belongs to a broader lab direction in cooperative and intelligent robotics. The research goals include robots sharing useful information, coordinating tasks and assisting people. Investigative monitoring and visitor assistance are related research applications. These broader goals do not establish that the Lunabotics platform already performs multi-robot excavation or that every lab application is a competition task.

Limits of this source: implemented multi-robot excavation; competition task requirements; deployment reliability.

## Lunabotics: intelligent autonomy development
> source: Arash: custom quadruped and robotics project brief, September 26, 2026; Arash: Lunabotics design connection and evolving status, November 5, 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

The autonomy research aims to help a robot interpret requests, use available knowledge, manage tasks across several steps and seek human guidance when information or decisions require it. Cooperative extensions consider exchanging information and coordinating tasks between robots. This is the intended autonomy direction; the knowledge base does not establish that the entire visitor-assistant stack or a LangGraph implementation is already integrated into the custom quadruped.

Limits of this source: complete autonomy integration; LangGraph deployment; unsupervised operating capability.

## Lunabotics development: CARA2 and MuJoCo
> source: Arash: leg, control and simulation development discussions, October-November 2026; Arash: Lunabotics design connection and evolving status, November 5, 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

Arash has reported a quadruped running in MuJoCo using CARA2 code and logic, and confirmed that this work belongs to the evolving Lunabotics project. Simulation is part of the control-development workflow. A simulated behavior is not evidence that the physical quadruped already reproduces it, and the available notes do not establish a validated simulation-to-hardware transfer result.

Limits of this source: repository revision; completed hardware transfer; simulation benchmark; validated gait speed.

## Lunabotics evolving leg design: three DOF and a five-bar linkage
> source: Arash: Lunabotics design connection and evolving status, November 5, 2026; Arash: leg, control and simulation development discussions, October-November 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

The current design direction uses a custom three-degree-of-freedom leg with a five-bar linkage and an extended C-shaped foot. Arash has discussed CARA-style linkage geometry with unequal link lengths and confirmed that this design work belongs to Lunabotics. The geometry is still evolving; final dimensions, actuator selections and assembled-robot specifications are not established by these notes.

Limits of this source: final link lengths; actuator model; final joint limits; total system degrees of freedom; assembled mass.

## Lunabotics extended foot and contact-control questions
> source: Arash: Lunabotics design connection and evolving status, November 5, 2026; Arash: leg, control and simulation development discussions, October-November 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

The leg-design work includes an extended C-shaped, snowshoe-like foot. Arash is examining how a changing contact location, foot orientation and ground slope should be handled in kinematics and whole-body control. These are active design and control questions. The available project notes do not establish measured traction, ground pressure, sinkage or an advantage over a point-foot design.

Limits of this source: proven traction improvement; ground pressure; soil sinkage; validated contact model; final foot dimensions.

## Lunabotics locomotion and whole-body-control development
> source: Arash: leg, control and simulation development discussions, October-November 2026; Arash: Lunabotics design connection and evolving status, November 5, 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

The control-development questions include adapting kinematics and contact handling to the custom legs and extended feet, following desired body motion while preserving balance, and handling operation near a leg-linkage singularity. Arash wants to build on the CARA control work without compromising its balance controller. The exact implemented controller changes, operating limits and hardware validation remain to be confirmed.

Limits of this source: final controller architecture; implemented controller modification; proven stability margins; maximum slope; validated motion limits.

## Planned experiment: mirror a simulated leg on physical hardware
> source: Arash: leg, control and simulation development discussions, October-November 2026; Arash: Lunabotics design connection and evolving status, November 5, 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

A proposed development experiment is to mirror the MuJoCo leg motion on one physical leg through a Teensy interface, accepting a small delay for synchronization. This would compare simulated and physical leg behavior during development. The conversation establishes the experiment as a plan, not as a completed test or proof that the full robot reproduces the simulation.

Limits of this source: implemented Teensy firmware; measured synchronization delay; completed mirroring test; full-robot transfer.

## Arash: Lunabotics autonomy lead and technical project contact
> source: Arash: UCF Lunabotics team responsibilities, September 27, 2026; Arash: Lunabotics excavation project and advisory role, October 26, 2026; Arash: Lunabotics design connection and evolving status, November 5, 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

Dr. Arash Raftari is one of the UCF Lunabotics leads, with a focus on autonomy and robot intelligence. He has also described his role as consultant and co-advisor to the team developing the excavating quadruped. He is a relevant technical contact for the project overview, autonomy and the development work he has described. Detailed responsibilities are shared with the integration and mechanics leads.

Limits of this source: live availability; sole ownership of all components; authority to promise funding or positions.

## UCF Lunabotics: documented team roles
> source: Arash: UCF Lunabotics team responsibilities, September 27, 2026
> reviewed: 2026-09-27
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash, fallah
> expires: 2027-03-26

The supplied project brief identifies Arash as an autonomy and robot-intelligence lead, Beny as the software-integration lead, and Liam as the mechanics and locomotion lead. Dr. Yaser Fallah is identified as the lab director and main advisor. These are the roles recorded in the September 2026 brief, rather than a complete student roster or a statement that everyone is currently present.

Limits of this source: complete team roster; Beny and Liam full names; live availability; new staffing changes.

## Beny: Lunabotics software-integration role
> source: Arash: UCF Lunabotics team responsibilities, September 27, 2026
> reviewed: 2026-09-27
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> expires: 2027-03-26

In the supplied project brief, Beny leads software integration for the UCF Lunabotics team. The role connects robot interfaces, sensing, locomotion-control interfaces and autonomy components into a working system. Exact drivers, message interfaces, software versions and completed integration milestones need confirmation from the integration team.

Limits of this source: Beny current availability; automatic dispatch to Beny; driver versions; completed integration milestones.

## Liam: Lunabotics mechanics and locomotion role
> source: Arash: UCF Lunabotics team responsibilities, September 27, 2026
> reviewed: 2026-09-27
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> expires: 2027-03-26

In the supplied project brief, Liam leads mechanics and locomotion for the UCF Lunabotics team. The role covers the structure, leg mechanisms, mechanical integration and locomotion development. Specific actuator selections, finalized gait settings and validated motion limits should be confirmed with the mechanics and locomotion team.

Limits of this source: Liam current availability; automatic dispatch to Liam; actuator specifications; validated gait settings.

## The custom Lunabotics quadruped and the Unitree Go1 visitor assistant
> source: Arash: custom quadruped and robotics project brief, September 26, 2026; Current Go1 visitor-assistant project description
> reviewed: 2026-10-09
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-04-07

The visitor assistant uses a Unitree Go1 platform. The Lunabotics quadruped is a separate custom robot-development effort. The Go1 provides a platform for the lab's visitor interaction, perception and supervisor-consultation work; a successful Go1 demonstration does not establish that the custom quadruped is complete or has the same hardware or deployed software.

Limits of this source: identical custom-robot hardware; complete software transfer; custom-robot readiness inferred from Go1.

## Lunabotics milestone and development status
> source: Arash: custom quadruped and robotics project brief, September 26, 2026; Arash: Lunabotics design connection and evolving status, November 5, 2026
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: arash
> expires: 2027-05-04

Participation in NASA Lunabotics is a stated project milestone. Arash confirmed on November 5, 2026 that the custom quadruped design is still evolving. The available information does not confirm a competition edition, accepted entry, event date, finished hardware, readiness percentage or validated excavation demonstration.

Limits of this source: competition edition; entry acceptance; event date; completion deadline; excavation demonstration.

## Lunabotics quadruped: recorded support and funding limits
> source: Arash: custom quadruped and robotics project brief, September 26, 2026; Existing lab administration contact policy
> reviewed: 2026-09-26
> level: operator_reported_project_information
> locator: Operator project statements; see referenced source notes for original dates and scope.
> contacts: fallah
> expires: 2027-03-25

The September 26, 2026 project brief recorded support for the custom quadruped effort from AMD and UCF's Department of Electrical and Computer Engineering. It did not provide amounts, award identifiers, funding periods or the form of that support. Current funding details and lab commitments need confirmation from Dr. Yaser Fallah under the existing lab administration policy.

Limits of this source: current support confirmation; cash versus equipment support; funding amount; award number; funding period; new commitments.

