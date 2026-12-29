# Lab Cell

A simulated robot lab you can talk to. Type a request, watch the plan get safety-checked, and see the robot carry it out.

**[Try it in your browser](https://jcohen-dev.github.io/lab-cell/)**

Nothing to install, no account and no key. The first start downloads about 12 MB and takes a few seconds.

![A robot arm among plate shelves, a liquid handler, an incubator and a plate reader. A card says the safety check caught a mistake before the robot moved.](screenshot.png)

## Things to try

- **Watch the demo:** a one-minute story with a caught mistake, a dropped plate and a recovery
- "Warm up plate 2, then measure it"
- "Measure every plate"
- **Unsafe plan:** the safety check sends a bad plan back to be fixed before anything moves
- **Close-up:** the camera follows the work, in light or dark mode
- **Drop a plate, Busy machine, Swap two plates:** cause a problem, even mid-run, and watch the robot notice and recover, or stop safely and say why

## What I built

- A planner that turns requests into step-by-step plans
- A layered safety validator that checks every step, and a repair loop that sends errors back to the planner
- Fault detection and recovery for dropped plates, busy machines and swapped plates
- This page: the same Python code running in the browser through Pyodide, with a Three.js scene that plays back what it did
- A separate local version with a PyBullet physics simulation and a live React and FastAPI dashboard

## What is real and what is not

- The planning, safety checks and recoveries are the project's real Python code, running on your device.
- The planner follows written rules. It is not live AI.
- The 3D view here is an animation of each run, not physics, and nothing controls real hardware.

## By the numbers

Measured on the local PyBullet version, not this page:

| Metric | Value |
|--------|-------|
| Seeded test scenarios | 200 |
| Injected faults detected | 100% |
| Full success | 81.5% |
| False alarms | 0 |

## How it was made

Built with Claude Code as a pair programmer. I set the direction, made the design decisions and reviewed the results; the AI wrote much of the code under my direction.

## Credit

Designed and built by jcohen-dev. [Portfolio](https://jcohen-dev.github.io/portfolio/) | [GitHub](https://github.com/jcohen-dev)

Uses [Pyodide](https://pyodide.org), [Three.js](https://threejs.org), [React](https://react.dev) and the [Inter](https://rsms.me/inter/) typeface, each under its own licence.

## Copyright

© 2026 jcohen-dev. All rights reserved. This build is published for viewing and use in the browser only; no licence is granted for the project's own code.
