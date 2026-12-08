# Code-Review Backlog

Open work only. This git-tracked file is the **cross-machine handoff** (office ↔
home ↔ P5000) -- per-machine Claude memory does NOT travel, so anything needed to
continue on another machine lives here, self-contained. Completed work is not
recorded here; it's in git history + the per-machine memory files.

Every fix must clear the gates in [`TDD_RULES.md`](TDD_RULES.md): `ctest` (all
pass) + `sesolver_vkcheck` (all PASS) + the `--selftest-*` arcs. Prefer RED-first
for any testable logic.

## Open items

- **[driver bug, 5090/Linux] Vulkan 1.4 hangs the GPU; running at 1.3 as the
  workaround.** At `apiVersion = VK_API_VERSION_1_4` the app device-losts on NVIDIA
  580.139.03 / Blackwell / Linux; at 1.3 it works (confirmed by 1-line A/B). Root-
  caused (3 independent audits): the `source_location` diagnostic pins the FIRST
  fault to the COMPUTE-side `normalize_buffer` (norm reduction, `vk_engine.ixx` `normalize_buffer`)
  during the startup atlas build -- **NOT the render path** (the earlier "render/
  present" hypothesis is REFUTED). ONLY the instance apiVersion enum differs
  (identical enabled features + SPIR-V, no 1.4-exclusive feature; VMA and ImGui
  are given the instance's 1.3); the spec lets a driver steer behavior on that
  integer, so 1.4 selects a broken NVIDIA driver path (GSP CTX_SWITCH_TIMEOUT / Xid
  109 class). No app-side hazard can produce the hang. **1.3 loses NOTHING** -- no
  1.4-exclusive feature is used, so this is a non-blocking workaround, not a
  regression. To pursue 1.4 later: (1) UPDATE the 580 driver -- the branch has a
  cluster of Blackwell Vulkan device-lost fixes across point releases
  (580.65.06 / .82.07 / .105.08+) -- and retest; (2) rebuild `sesolver_vkcheck` at
  1.4 (one-line flip, shared Boot path) -- HANG ⇒ minimal compute-only repro to file
  with NVIDIA; PASS ⇒ trigger needs the presenting device + graphics/async-compute
  concurrency, mitigate in-app (skip present during atlas build, or run the startup
  reduction on the graphics queue). Adjunct: run the app at 1.4 with
  `SES_VK_VALIDATION=1` -- validator silent on the normalize submit ⇒ driver-bug
  confirmed. 1.4 lives isolated in commit `649826b` for easy A/B.

- **[verify] GPU marching-cubes oracle on 5090/Linux.** The cyclic-hue colour
  metric + valid sort key (a discontinuous-wheel abs-RGB compare false-failed on
  the RTX 5090) is fixed but *unconfirmed on that hardware* -- could not reproduce
  on the RTX 4060. Needs a Linux/5090 `sesolver_vkcheck` re-run to close.

- **[verify] Wayland swapchain sizing (2026-11-20).** `SwapchainPresenter::
  set_window_extent` and the `currentExtent == 0xFFFFFFFF` branch of
  `create_swapchain` (the surface leaves its size to the swapchain) compile but
  were never run: the review machine had neither a Wayland session nor an SDL3
  build. Needs one launch with `SDL_VIDEODRIVER=wayland`, including a window
  resize and a minimize/restore.

- **[verify] Leaving the GPU path (2026-11-20/21).** Every director leaves it
  at the next `run_frame` after `device_lost` latches (the 2D scenes when they
  next step, the only time they check the latch), and every one but spins at
  the first failure of an upload / readback / download it cannot run without
  (2D scenes: each step loop finishes its batch on the CPU from the last good
  `psi_`; landau2d / doubleslit2d keep the GPU path when the boot upload of
  `psi_` is refused (`psi_` stays dirty) and leave if the first batch's
  re-upload fails too; spins only on the latch: its engines' `upload` and step
  calls return `void`, and a failed `begin` latches no `device_lost`; the 3D
  base family through `BaseDirector::leave_gpu_path` and its
  `after_leaving_gpu` hook, which the potential / field-table / state upload
  failures share; H2+ also returns its rotor to the boot axis, the only one
  the CPU steps in). On a live device the exit gives back what only the GPU
  path used -- surface buffers, relax tables, the molecule scenes' cached
  states, hydrogen's deflation set and jump scratch; on a latched one the
  handles are forgotten instead. All compile-checked only -- a failure cannot
  be provoked without a device. The vkcheck fault seam (`ctx.fault`) could
  drive a director-level check: two arcs (2026-12-07) arm it from the app,
  `--selftest-probe-fault` its `begin` flag around the 3D psi probes' readback
  and `--selftest-project-fault` its `project` flag around a state
  projection's deposit (hydrogen, the trap). A failed `begin` latches no
  `device_lost`: the caller sees the failure (`ensure_cpu_current` /
  `project_psi` return false) and the scene keeps the GPU path, so neither
  exercises an exit.

- **[low] What a scene on the CPU path still holds on the device.** After
  `leave_gpu_path()` the engine's core stays allocated until the scene is
  left: psi, V, the phase tables, both display volumes, the flow-velocity
  volumes, and the atom model's resident states (`AtomModel` has no release).
  `engine_.destroy()` at the exit would free all of it, but the renderer
  keeps the volume and velocity views bound and only re-points them when a
  fallback texture exists (`point_volume_binding`, `point_flow_velocity_
  binding`): it has to drop those bindings first. Also a policy question
  left as it was: hydrogen continues an excited relax as a GROUND relax on
  the CPU (labelled so), the molecule scenes go back to real time.

- **[decision] After the `device_lost` latch the fallback is not visible.**
  `SceneRenderer::render` returns at once when the latch is set (2026-11-21;
  before, it ran its uploads first and failed at `OneShot::begin`), and the
  presenter keeps presenting: the panel and title follow the CPU simulation
  while the scene image stays the last frame -- for hydrogen's older fallback
  as well -- and the 3D scenes grind 256^3 CPU steps on the UI thread for a
  picture nobody sees. Proposed direction (external review, 2026-11-21; not
  implemented -- it needs a device and an app build to check): split by
  CAUSE, not by owner.
  - A real `VK_ERROR_DEVICE_LOST` takes every queue of the `VkDevice` with it,
    so a latch per owner (engine vs renderer) cannot bring drawing back: stop
    the clock, say "GPU lost" in the panel/title, and do not step on the CPU.
  - A fence TIMEOUT (a slow GPU on a long batch, 2026-10-09 A) leaves the
    device alive, yet sets the same latch and takes the renderer down with
    the engine. Do not latch `device_lost` for it; the engine then needs a
    "stalled" state of its own, because the one-shot command buffer is still
    pending and must not be reset.
  - Allocation / upload failures already leave the device alive and unlatched:
    the directors go to the CPU and the renderer draws it (the Surface view
    and the device-only modes follow since 2026-11-21).

- **[accuracy] H2+ m > 0 orbitals next to the bond axis (2026-11-21).** The
  sampling now goes through the smooth parts and the axis is an exact node,
  but two resolutions remain. (1) The baked table has 256 uniform xi nodes up
  to 43.7, i.e. 0.17 apart, and the smooth part of 1pi_u falls by a fifth
  over the first interval (`Spheroidal.BakedPiUIsTheLivePiUOnTheGrid`: 1.6 %
  of the peak in the first cells off the internuclear segment) -- a graded
  xi grid, dense near 1, would fix it. (2) The live finite-difference solve
  has a slowly decaying boundary layer at the axis ends for ODD m, radial
  and angular: Lambda / sqrt(xi^2 - 1) of 1pi_u runs 17 % and 2.4 % high at
  its first two centres, M / sqrt(1 - eta^2) 8.6 % high at 1 - |eta| = 0.008,
  2.2 % at 0.031, 1 % at 0.063, 0.4 % at 0.16 (review, against an exact
  associated-Legendre expansion; even m is exact to 1e-4). It is baked into
  every m = 1 row and bounds the cone about the axis beyond the nuclei at
  ~9 %. Cure: solve for the smooth part (Lambda = (xi^2 - 1)^(m/2) f, same
  in eta), regenerate, and pin it with the Legendre oracle; `smooth_part`'s
  hold-the-neighbour rule for odd-m eta ends can then go back to the cubic.
  (Also: the generator prints xi_max with %.8e, so the loader's xi nodes sit
  5e-9 off the generator's -- harmless at the table's nine digits.)

- **[low, deferred] Extract a `MeasurementEngine`** from `HydrogenDirector`
  (`run_partial_measure` / `rebuild_psi_from` / `sin_partner`, ~140
  lines; `project_manifold_out` already lives in `BaseDirector`). Deferred: the shared `cpu_is_truth_`/display-bridge/engine coupling
  makes the extraction low-cohesion -- it would need a fat back-reference into
  `HydrogenDirector`, so the churn on the (refactored, manually-verified) shell is
  not worth the negligible cohesion gain. Revisit only if that coupling is broken
  first.

- **[physics] No quantitative `⟨L_z⟩` / probability-current diagnostic, and the
  m-sign handedness is untested.** The ±m ring states are preparable (via the L_z
  partial measurement) and the flow streaklines *visualize* the current, but there
  is no `⟨L_z⟩` number and the m-sign's absolute handedness vs Larmor rotation
  under B is unverified. A B-on ring-rotation check would pin the handedness.

## See also

- [`TDD_RULES.md`](TDD_RULES.md) — the verification gates every fix must clear.

## 미결 설계 결단 (2026-09-26, 사용자 판단 대기)

2026-09 사이클(대역제한 Coulomb → 회전 배치 → 해석적 Ehrenfest 힘 → 광자 방출 보존
감사)에서 리뷰 워크플로가 확정했으나 **설계 결단이 필요한** 항목. 확정 버그(스트릭
나선 반전, 기울기 오라클, 주석)는 처리 완료. A(회전자 총에너지 계약 = dt 수렴 +
2 mHa)·B(EigenstateFlush 0.98)·C(h/2 에너지 2 mHa)는 추천대로 확정(2026-09-26).
각 항목: 현상/증거 → 물리적 의미 → 옵션과 트레이드오프 → 추천 → 비용/계약.

### D. MCWF no-jump 감쇠의 8상태 절단
- **위치**: `scenario/src/hydrogen_director.ixx` `apply_mcwf_damping`
  (`kMcwfMaxStates = 8`), `solver/src/vk_engine.ixx` `kMcwfSlots = 8`
  (`mcwf_axpy.comp`의 슬롯 배열).
- **현상**: no-jump H_eff 감쇠 exp(−Γ_s dt/2)를 인구 ≥1e-3인 상태 중 **상위 8개**에만
  적용. 광자 점프 후 목적 상태가 9개 이상인 그룹(n=6→5: n=5의 25개 상태 대부분이
  한 진동수 그룹)에서 나머지 상태는 감쇠되지 않음 → 조건부 중첩의 상대 진폭
  (l-혼합·방향)이 정확한 H_eff 진화에서 벗어남. 누락 상태는 감쇠된 상태 대비
  e^{+Γ_applied t/2}만큼 상대 성장(수명 1회당 O(50%)); 3d→2p(목적 3개)는 무영향.
- **물리적 의미**: 점프 사이 상태의 "정직한 조건부 진화"가 큰 껍질에서만 근사.
  점프 확률(rates)은 전 상태 인구로 계산되므로 통계는 맞고 **상태 모양**만 왜곡.
- **옵션**: (a) 후보 전부를 8개씩 청크로 융합 디스패치 반복 — 코드 ~20줄, 8개 초과일 때만
  디스패치 추가; (b) `kMcwfSlots`를 32로 확장 — UBO·셰이더 배열 변경, 항상 큰 UBO;
  (c) 유지 + 문서화(현 상태).
- **추천**: (a). **계약(RED)**: vkcheck `mcwf_axpy` 25항 청크 결과 == CPU
  `ses::nojump_damped_amplitudes`(이미 단위 테스트됨) 전 상태 적용값; 디렉터 심은
  기존 `apply_mcwf_damping` 경로에 후보 수 25인 인구 벡터로 순회 검증.

### E. Larmor 방사 판독의 중심차분 스텐실 (대역제한 V에서 9% 저평가)
- **위치**: `solver/shaders/mean_force.comp`(셰이더 내 주기 중심차분),
  `vk_engine.ixx` `enable_mean_force`/`mean_force`(이제 `v_buf_`를 직접 읽음), 소비자 `base_director.ixx`
  `run_real_time_batch`(`radiated_power_`), `hydrogen_director.ixx` 동일; 타이틀
  "emit P".
- **증거(리뷰 재현)**: 1s+p_z 중첩·단일 대역제한 핵·h=0.3125: 해석 ⟨∇V⟩_z 0.25942,
  스텐실 0.24768(비 0.955 → P 비 **0.912**), 격자 정확 d⟨p⟩/dt 0.25955(1.0005).
  h=0.156: 스텐실 비 0.9865. 원인: sin(kh)/(kh) 전달함수가 Nyquist까지 내용이 있는
  대역제한 V를 깎음(회전자 힘에서 24% 저평가와 같은 기전; 회전자는 (b3)에서 해석
  힘으로 해결됨).
- **물리적 의미**: 표시 전용(P 값)이며 점프·상태에 무영향. 하지만 "Ehrenfest 가속"
  숫자가 격자 진실과 9% 다름.
- **옵션**: (a) 중심 목록(≤16, 전하 Z 포함) UBO를 받는 **해석 힘 커널**
  (`two_center_force` 일반화; `coulomb_mean_force` 합) → 수소(1)·H2+(2, 회전 시
  갱신)·벤젠(12)·러더퍼드(1)에 적용, 비Coulomb 씬(HO·우물·2D)은 스텐실 유지;
  (b) 스펙트럴 기울기(FFT·ik) 커널 — 임의 V에 격자 정확(1.0005), VkFFT 스크래치 3회/판독
  (판독은 타이틀 주기당 1회라 감당 가능); (c) 유지 + 라벨("stencil, −9% at h=0.31").
- **추천**: (a) — 단순하고 Coulomb 씬에 정확; (b)는 일반성이 장점이나 스크래치 관리
  필요. **계약(RED)**: vkcheck `mean_force(centers)` vs CPU `coulomb_mean_force` 합
  1e-5; 수소 아크에 "P 판독 = 해석값 ±1%".

### F. 점프 라벨이 조건부 방향을 지움
- **위치**: `hydrogen_director.ixx` `on_decay_jump` →
  `kStateSpec[dominant_to].name`; `core/src/emission.ixx`
  `collective_decay_interval` `dominant_to = argmax|c|`.
- **현상**: σ 광자(ẑ 방향) 후 상태 (2p_x + i·2p_y)/√2 가 "→ 2p_x"(|c| 동률은
  정렬 순서로 결정)로 표시. 스펙트로미터 라벨·stderr 로그도 동일. 상태 자체는 정확.
- **물리적 의미**: 표시가 "실수 tesseral 붕괴"처럼 읽혀 QED 조건부 상태(광자 방향
  기준 원자 각운동량)를 숨김.
- **옵션**: (a) "n=2 l=1, ⟨L·n̂⟩ = −1.00 ħ" 형식 — 광자 방향 n̂ 기준 원자 각운동량
  기대값(축상 검출 시 정수, 비축상 시 분수) 표시; 필요 코어: tesseral 기저 L 행렬로
  ⟨L·n̂⟩ 계산(단위 테스트: 축상 3d_z²→2p, λ=+1 → −1.000); (b) 성분 나열
  "0.71·2p_x + 0.71i·2p_y"; (c) 유지.
- **추천**: (a). 비용: 코어 함수 1개 + 단위 계약 2개 + 라벨 문자열.

### G. 선운동량(광자 반동) 미모델
- **현상**: 점프 경로에 반동(e^{−ik·r}) 없음, 핵은 고정 퍼텐셜 중심 → 총 선운동량이
  **정의되지 않음**(위반이 아니라 부재). 방출 패턴이 n̂→−n̂ 대칭이라 평균 반동 0;
  사건별 요동만 누락. 수치(Lyman-α): ħk = 2.7e-3 au(전자 운동량 폭 1 au의 0.3%),
  핵 반동 에너지 2.0e-9 Ha(선폭 대비 무시), 이동 1.5e-6 bohr/au(1셀 이동에 광자
  수천 개).
- **옵션**: (a) 문서화만(모델 한계; 핵 자유도가 있는 회전자만 J 부기);
  (b) 질량중심 P 장부: 광자당 −ħk n̂ 누적을 패널에 표시(퍼텐셜은 그대로 — 이동이
  표시 불가 크기); (c) 전자에 e^{−ik·r} 킥 — **기각**(반동은 질량중심 몫, 전자에
  주면 물리 오류).
- **추천**: (a)+(b). 비용: Vec3 누산 + 패널 한 줄 + 단위 계약(광자 1개 후 P = −ħk n̂).

### H. 아틀라스 합성 상태의 연속체 후광 — **완료 2026-09-26** (하위 결정 H2 미결)
- **정정(2026-11-07)**: 아래의 145 mHa·Var 1.8 Ha²·연속체 3.7 %와 k≥2의 겹침 0.99·
  E 3 mHa는 대부분 baked 아틀라스 **로더의 좌표 규약 버그**를 잰 값이다(생성기와 로더가
  ξ/η 표본 위치를 다르게 해석해 프로파일이 ~0.43 ξ 밀리고 첨점에 0.4 bohr 평탄부;
  `14702f8`에서 수정, `BakedGroundIsTheLiveGroundOnTheGrid`가 고정). 수정 후 합성
  1sσg는 격자 바닥보다 **~11 mHa** 위(Var **~0.7 Ha²**), 플러시 후 겹침 > 0.9999·
  |E − E_grid| < 1 mHa; k = 2..4 플러시 잔차(1 − 겹침)는 1e-5 / 1.3e-4 / 1.4e-3.
  따라서 **H3(상위 멤버 τ 연장)은 사실상 불필요**하고, H2의 크기 근거도 이 값으로 다시 잴 것.
- **결과**: 프로브가 크기를 정정 — 합성 1sσg는 격자 바닥보다 **145 mHa** 위(Var 1.8 Ha², 연속체 3.7%), σu* 30 mHa. GREEN: `prepare(k)` 후 GPU ITP τ=2(`ses::kH2plusAtlasFlushSteps` 40 × `kH2plusAtlasFlushDtau` 0.05), 하위 멤버(현재 축으로 합성) 딜플레이션, 테이블은 `current_potential()`; 겹침 0.9998, 격자 바닥 0.2 mHa; h2p 아크 격자 ⟨H_el⟩(σu*) −0.6555(Δ 2.9 mHa), 회전자 아크 ⟨H_el⟩ 드리프트 2.7e-4 → **2.0e-5 Ha**.
- **커버리지 보완(2026-09-28)**: 노출 멤버 k=0..4·기울어진 축까지 계약 확장. k≥2는 τ=2로 수렴 격자 상태에 0.99 겹침·E 3 mHa(2pπu 0.9936/2.4 mHa, 2sσg 0.9951/1.4, 2pσu 0.9959/0.7) — 결손은 표본화된 궤도의 **같은 대칭 상위 속박 상태 혼입**(2pπu 안의 3pπu, ΔE 0.23 Ha → 플러시당 e^{−0.47}); 하위 멤버 사전 플러시(6~40스텝)는 무효(σ 하위는 대칭상 직교). 완전 수렴엔 τ≈15(≈300스텝, 256³에서 ~5 s/멤버; 최상위 멤버는 ΔE→0이라 불가) → **H3(미결)**: 상위 멤버 τ 연장 vs 현 τ=2 유지(추천: 유지 + 잔차 문서화).
- **H2(미결)**: S 랜덤 중첩은 미플러시(타이틀 "(sampled, unflushed)"). 옵션: (a) 멤버별 플러시 상태 캐시(134 MB/멤버, 축 회전 시 무효화) 후 중첩 — VRAM 정책 확인 필요; (b) 짧은 τ=0.3 플러시(Var 96% 제거, 가중 ≤13% 변화, 라벨 필요); (c) 유지. 추천 (a).
- (원안 기록) - **증거(계측)**: H2+ 아틀라스 σg 합성 직후 전체 ⟨r²⟩ 3 → 53 bohr²(100 au 사이),
  P(r<4 bohr) 0.977 → 0.960; 대역제한 격자 바닥과 겹침 0.989(EigenstateFlush).
  코어 96%는 핵을 따라 정확히 회전(회전 가시성 문제와 무관).
- **물리적 의미**: 첨점 표본 상태의 격자 비고유 성분이 상자로 퍼져 흡수체 없는 주기
  상자를 돌며 리플을 만듦(비물리 표시 잡음). 아틀라스 표시 에너지(정확 −1.1350)와
  격자 ⟨H⟩(≈−1.115, +20 mHa 이산화)의 불일치는 별개.
- **옵션**: (a) 합성 직후 짧은 ITP 플러시(수소 post-collapse flush 패턴; 6스텝
  dτ 0.05 = τ 0.3은 첨점 교정용이라 후광 제거엔 τ≈1~2 필요 — 측정 후 결정);
  (b) 유지(iso 25% peak 표시라 후광은 거의 안 보임); (c) 아틀라스 대신 격자 relax
  상태 표시(에너지 표시도 격자값으로).
- **추천**: (a), τ는 RED 계약으로 결정: "플러시 후 P(r<4) > 0.99, 격자 E 변화 < 5 mHa".

### I. 러더퍼드 backscatter 정의
- **위치**: `scenario/src/rutherford3d_director.ixx` `after_step_batch`:
  `back_ = max_t Σ_{x<−30}ρ / Σρ`(남은 norm 대비 왼쪽 층 비율의 시간 최대).
- **문제**: "반사 확률"이 아님 — 흡수체(폭 10)가 반사 패킷을 먹는 동안 비율이 오르고,
  흡수 후반에는 잔류에 의존. 아크 계약 `back > 0.1`(측정 0.15)는 이 정의에 묶임.
- **옵션**: (a) 벽별 흡수 손실 tally(absorb 커널이 벽별 부분합 출력) → 반사 =
  −x 벽 흡수 누적, 물리량("θ>90° 산란 확률")로 승격 + 고전 Rutherford
  P(θ>90°)와 비교하는 아크 계약; (b) 유지 + 라벨 정정("left-layer share");
  (c) 삭제.
- **추천**: (a). 비용: absorb 커널 부분합(6벽) + 엔진 판독 + 디렉터 tally + 아크 계약.

### J. "전자 구름이 핵과 함께 돌지 않는다" 관찰 (정보 대기)
- **계측 결과**: 실제 씬 경로(--selftest-rotor)에서 코어(r<4) 2차 모멘트 주축이 핵 축과
  함께 z → −y로 90° 회전(⟨yz⟩ 부호·크기 일치), ⟨H_el⟩ 드리프트 2e-4 Ha(구름이 90°
  어긋나면 ~0.5 Ha 상승해야 함) → **물리 ψ는 따라 돎**. 브리지(psi→볼륨)·플립·
  Surface `mc_dirty_` 경로도 매 배치 작동.
- **확인 필요(4가지)**: ① 표시 궤도가 1sσg였는지(종횡비 1.26의 거의 구형이라 회전이
  잘 안 보임; π 궤도/S 랜덤은 뚜렷); ② 시간 배율·킥 크기(1 ħ: ω≈3e-4 → 한 바퀴 14분;
  J=35·배율 1: 1.5°/s); ③ 실행 exe가 b2·b3 이후 빌드본인지; ④ 뷰 모드와 "정지"
  vs "퍼짐"(후자는 H의 후광).
- **가능한 개선(지시 시)**: 축 방향 표시선, 기본 궤도를 π로 안내, H의 플러시.

## 2026-10-09 전수 검수 — 미해결 항목 (수정분은 git log 참조)

전 소스(core/solver/viz/scenario/app/tests/shaders/build)를 검수한 결과 중 **이번
사이클에서 고치지 않은** 항목만 적는다. 확정 수정(코어 풀 예외 안전성·1D twiddle
캐시·UBO 슬롯 stride·비동기 배치 드레인·전역 변수 제거·core-only 빌드 복구 등)은
커밋 메시지에 있다. 우선순위순.

### A. 이식성·정합성 버그 (NVIDIA 밖에서 드러남)
- **[solver] 1D 디스패치 수가 Vulkan 보장 한계(65 535)를 넘는다.** `mul_groups_ =
  group_count(cells_)`는 256³에서 65 536, `fft_lines_[0..2]` 모두 65 536. MC 경로의 블록 가드(`mc_nblocks_ > 65535`)는
  classify/emit만 보호하고 `mc_density`·`bridge_store`도 `mul_groups_`로 디스패치(NVIDIA 2³¹−1이 숨김).
  `maxComputeWorkGroupCount`를 조회하고 2D 디스패치 또는 grid-stride로.
- **[solver] 제출 간 가시성 규칙이 두 가지.** `Recorder{cb, true}`(배치 첫
  디스패치 무배리어)는 "이전 제출은 펜스 완료"를 전제하나 `norm_and_peak`·
  `project_psi`·`scale` 등은 선행 배리어를 둔다. `upload_raw`는 compute→transfer
  WAR 배리어가 없고 `relax_deflated_step` 체인(inner→subtract→renorm)도 무배리어.
  규칙 하나: psi/V를 만지는 모든 OneShot은 적절한 선행 배리어로 시작(스핀 엔진
  `measure_exact`·`chebyshev_step` 동일).
- **[solver] 실패 경로 정합성.** `transition_volume`은 기록 시점에 레이아웃
  메모를 갱신해 미제출 배치가 메모를 어긋나게 함(실패한 배치 뒤의 표시 flip과
  synth/normalize의 성공 오보고는 이번에 수정). `vkWaitForFences` TIMEOUT을
  device-lost와 동일 취급(느린 GPU에서 10 s 배치는 손실이 아님).
- **[viz] 엔진→렌더러 교차 큐 읽기에 가시성 연산이 없다**(컴퓨트 전용 큐는
  FRAGMENT/VERTEX_INPUT 스테이지를 이름할 수 없음) → `render()` cb 첫머리에 전역
  `VkMemoryBarrier2` 하나. `dump_scene_bmp`는 transfer→host 배리어·invalidate 없이
  매핑 메모리를 읽음. 스왑체인 재생성 시 `oldSwapchain` 미전달.
- **[solver] `project_deposit` groupshared 46 KB·`mc_scan` 1024 레인·subgroup
  arithmetic 요구**를 부팅 시 확인하지 않음(보장 최소 16 KB/128 레인).
  `DeviceContext::create_device`의 1.3/sync2 부팅 게이트 옆에서 `maxComputeSharedMemorySize`·`maxComputeWorkGroupInvocations`·`subgroupSupportedOperations`를 읽어 거부(또는 폴백)하고, vkcheck `check_device_features`에도 같은 바닥값 단언.

### B. vkcheck 오라클 강도
- 스핀 검사 허용 오차가 **절대값**(2e-3, 2e-4, ~6e-5): 피크 성분 대비 chebyshev 2e-3/4.1e-2 ≈ 5 %(느슨), engine-step 2e-4/8.6e-2 ≈ 0.2 %(적정; 둘 다
  Néel 곱상태 출발), gates 6.1e-5/4.6e-3 ≈ 1.3 % → chebyshev·gates부터 `ErrStats::tol(0, rel)`로.
- 마칭큐브 knife-edge 가드 `1e-9·peak`는 fp32 1 ulp(≈1.5e-8·peak)보다 작아
  정확-개수 단언이 잠재적 flaky → ≥1e-7·peak.
- fp16 왕복 허용 오차 5e-3(|x|<0.5의 법정 오차는 RTE 1.2e-4·RTZ 2.4e-4); `check_engine_bridge`처럼
  `f16_quantize`(RTE) 또는 RTZ 양자화와의 비트 일치를 요구할 것(RTE 단독은 RTZ 구현에서 거짓 FAIL). `flow_velocity` 커널은 오라클이 전혀 없음.
- `spin_fused_gate`/`spin_permute`는 베이크·검증되지만 런타임 소비자가 없음("Stage 2/3"
  주석은 정정됨). `check_lattice2d_size_guard`는 거부를 동작으로 이미
  단언(가드 제거 시 비트 비교 FAIL)하고, 2026-11-21부터는 `set_lattice`의 반환값으로도
  읽는다(디렉터는 거부를 보고 GPU 경로를 떠난다).
- 13개 raw-kernel 검사가 같은 ~40줄 픽스처를 반복(~600줄) → `KernelFixture`.

### C. 성능 (측정 근거 있음)
- **[viz] 마커 VBO 매 프레임 재구축 + `vkDeviceWaitIdle`** — 회전자 씬은 핵
  마커가 매 프레임 움직이므로 구 메시 테셀레이션·버퍼 재생성·디바이스 idle이
  매 프레임. 인스턴스드 단위 구로. 나머지 5곳의 `vkDeviceWaitIdle`(resize/
  overlay/staging/mesh 성장)은 정확성에 불필요하며 엔진 비동기 큐를 세움.
- **[viz] 프레임당 직렬 펜스 대기 3회**(render submit_and_wait → presenter 펜스
  → 엔진 배치). scene+post+blit을 한 제출로, 펜스 대기는 다음 프레임 첫머리로.
- **[scenario] 스텝마다 전체 상태 왕복**: doubleslit은 화면 열 512개를 읽으려고
  매 스텝 2 MiB fp32 다운로드 + 4 MiB double 언팩, 스텝마다 펜스 제출(x16의 256스텝/프레임에서 ~512 MiB/프레임); qpc는 스텝마다 readback→CPU CAP→
  업로드. GPU 쪽 열 판독/마스크 reduction으로.
- **[core] 스레드 핫패스 안의 직렬 16.7M 패스**(셀마다 독립인 채움은 2026-11-20에
  `parallel_for_each_cell`로 옮김; 남은 것은 순서가 계약인 reduction):
  `norm_sq/normalize/inner_product`(relax_deflated 스텝마다 디플레이션 벡터당 1회,
  `multi_quantum_jump` 채널당 1회; 256³에서 44/83/142 ms), 3D 관측량(`mean_energy` 660 ms),
  `project_radial_angular`(36 Y_lm × 셀, vkcheck 오라클), `marching_cubes`(1.0 s),
  `probability_density`(120 ms). 청크 순서 `parallel_sum`으로 결정적이게 가능하나 직렬
  합과는 비트가 달라짐(값 고정 테스트 재확인 필요); `apply_dipole_halfkick`의 인접 킥 병합.
- **[core] `rotation.ixx axis_shear`**: 라인마다 twiddle 재할당 + 셀마다 sincos
  (256³·3 shear·2회/스텝 ≈ 79만 회 twiddle 재구축(라인당 fft+ifft 2회)). `magnetic.ixx`의 인접 반회전도
  병합 안 함(주석은 이번에 정정). `kick()`은 호출마다 268 MB 테이블 생성.
- **[solver] relax 테이블을 complex로 저장**(`damp_mul`로 R32 가능 → VRAM·대역폭
  절반); `relax_deflated_step`은 스텝당 (2L+3)회 펜스 제출; Chebyshev 루프는
  반복마다 버퍼 2개 복사(디스크립터 순환으로 0회).
- **[core]** 풀은 n이 작아도 모든 워커를 깨움(직렬 임계값 없음), 영역마다 `std::function` 할당.

### D. 설계·구조 (결단 필요)
- **[scenario] spins 정확 모드 틱당 8스텝 vs 평균장 20스텝** — "다이얼이 유일한
  배율" 계약 위반. baseline은 이번에 정직하게 고쳤으나 틱 자체는 그대로: 스텝 수를
  통일하고 CPU 정확 경로는 틱을 드롭할지 결정.
- **[scenario] corral `10.1734681`은 j₁,₃(J0 영점 아님)** — 펜스가 antinode에
  놓임; 주석 4곳이 각각 다른 말(j0_10, 3rd zero of J0 …). 의도한 k_F R을 정하고
  상수·주석 정렬.
- **[scenario] 셀프테스트**: 벽시계 데드라인 15곳 이상(`after(2000/30000/180000)`)
  이 "never wall-clock" 계약과 모순; `--selftest-qdot` 무제한 폴링(행 가능);
  `kArcSpecs`/`kArcs` 두 테이블이 강제되지 않음 → 한 테이블 + `static_assert`.
  프롤로그/에필로그 반복(~20/~38회).
- **[scenario] HydrogenDirector**: 42개 가상함수 API, NVI `set_real_time()` 밖에서
  실시간으로 두는 곳 12곳(`stepping_ = RealTime` 직접 대입 6곳, `leave_relax()` 5곳,
  키 E 결과가 거치는 base `measure_energy_collapse` 1곳;
  NVI "모든 복귀 경로가 다이얼을 지운다"는 문서 주장과 불일치),
  base 본문 5개 중복. `FieldState/LaserDrive/AtlasBuilder` 추출 + `enter_real_time()`.
  `AtomModel`의 resident-cache API ~70줄과 hydrogen의 fp16 "atlas precision"
  로그는 orbital-free 리팩터 이후 데드 코드.
- **[scenario] 7개 디렉터 패밀리가 pacing/time_scale/stub 블록을 복제**(~50줄×6);
  `steps_per_tick` vs `steps_per_tick_x1` 이름 두 벌; `ses::Rung`/`ses_shell::Rung`
  중복; `ho_ladder(bool)`/`ladder(bool)`/`set_solenoid(bool cut_up)`/`Recorder{cb,true}`
  bool-trap; 2D 디렉터 3곳의 `{Engine, ok, dirty, rb}` 번들과 seed→normalize→
  dirty→peak 관용구 → `PlanarEngineSync`/`seed_plane`.
- **[solver] Engine 3.9k줄 god class**(OneShot 블록 34회, 디스크립터 쓰기 115회,
  수동 UBO flush 18회; `ses_vk::write_ubo`와 이름만 같은 멤버 `write_ubo`) →
  `submit_compute/update_ubo/wire` 헬퍼, 서브시스템 분리, `Kernel/DescriptorArena`
  RAII 래퍼(create/destroy 2단계 + 36줄 수동 teardown).
- **[core] 삼중대각 고유해법 3벌**(`radial`/`spheroidal`/`bloch`, 피벗 nudge·
  반복 횟수·시프트가 이미 드리프트) → `tridiag` 네임스페이스 하나.
- **[core/arch] `soft_coulomb_potential`이 export되어 vkcheck 픽스처 14곳·bench·
  단위 테스트에서 쓰임** — "No soft-Coulomb anywhere" 규칙과 코드가 모순.
  테스트 전용 모듈로 이동하거나 주석으로 한정.
- **[app] 패널 슬라이더 13개가 디렉터 진실을 읽지 않음**(+ 부팅 상수 12개 수동
  미러); 2-글자 capability 포워더 20개; `refresh_status()` 매 프레임(타이틀
  dirty 플래그 무력화); CLI 파싱 2벌(Boost + raw `starts_with`); 창 제목 수소 고정.
- **[build]** `ses_slang.cmake`의 slangc 다운로드에 `URL_HASH` 없음; `.clang-format`
  (ColumnLimit 100, BinPack false)이 실제 코드(80열 bin-packed) 174/190 파일과
  불일치 — 설정을 코드에 맞추거나 삭제;
  clang-scan-deps가 여전히 `-fcx-limited-range` 경고 출력.

### E. 작은 정확성 가드
- `absorbing_mask`: 주기 격자에서 `d_hi = xmax − x`라 셀 0과 셀 n−1이 한 셀
  비대칭. `quadratic_cap_mask`: k=0 평면만 채움(전제조건이 주석뿐). `vec normalized()`
  /`look_at` 퇴화 입력에서 NaN. `gen_h2plus_atlas` n==1 clamp UB. `sphere_mesh`
  rings<2 0으로 나눔.
- 벤치/테스트의 `soft_coulomb`, `bench_main`의 "per-frame hot path" 주석(CPU 경로).

### F. 테스트 스위트 (툴링 검수분, 미해결)
- **`ladder_test.cpp` `LadderCap.MatchesTheIndependentlyMeasuredCleanCap`은 동어반복**:
  `measure_clean_cap`이 `ladder_cap`과 같은 시드·같은 `ladder_raise`·같은 1e-6
  기준을 다시 쓴 것이라 `|diff| <= 1`이 실패할 수 없음. `ladder_cap`에는 물리
  오라클이 없음(측정 곡선 regression lock만) → 에너지 분산 기반 등 독립 오라클.
- **느린 테스트 10개가 직렬 191 s 중 140 s**(RotorEhrenfest 50 s, AtlasFlush 26 s,
  EggBox 16 s, RotorJMax 14 s …)인데 ctest `LABELS`/`TIMEOUT`이 없고, 같은 64³
  relax를 테스트마다 반복(`SetUpTestSuite` 없음). 기본 `CMAKE_BUILD_TYPE=Debug`
  강제는 README의 "Debug는 기어간다"와 충돌(`RelWithDebInfo` 또는 강제 해제).
- **중복 헬퍼**: `cube()` 8벌(시그니처 3종) + 이름만 다른 같은 헬퍼 3벌(`imaginary_tables_test`/`propagator_tables_test`의 `cube4()`, `marching_cubes_test`의 `cube_grid()`), `max_abs_diff` 3벌, `node_count` 3벌
  (`radial_test`의 무임계 `count_interior_sign_changes` 포함), |⟨a|b⟩|² 6벌(`overlap_sq`·
  `overlap2`·3D `population`), `expect_watertight` 2벌, 3D `energy_variance` 2벌(코어에는 1D만),
  손으로 만든 2D CAP 3벌·2D 패킷 필러 4벌·corral 링 2벌, `axpy` 루프 14곳 →
  `test_util.h`(매크로 게이트 대신 분리 헤더)로.
- **stdout 잡음**: 9개 파일 21곳의 `printf`가 녹색 실행에서 33줄 출력 → `SCOPED_TRACE`/
  `RecordProperty`.
- **다중 관심사 테스트**(`potential_test` 412-458, `lattice2d_test` 208-262·376-446,
  `molecule_test` 32-83 …)와 근거 없는 허용 오차(`lattice2d_test` 0.4/0.15/0.2,
  `corral2d_test` 0.6×/2×, `rotor_test` 30..42)는 항목별 분리·유도.
- **빠진 음성 테스트**: `Grid1D{n<=0}`, `absorbing_mask(width > box)`,
  `photon_flight_frames(de<=0)`, `bound_states_1d(count > n)`, `Scheduler::cancel(unknown)`,
  `every(period<=0)`, `ho_eigenstate(n<0)`.
- `TEST_P` 후보: 디렉터 레지스트리 전체에 대한 pacing/`set_real_time`/`handle_key`
  계약(현재 23개 중 2개만), 해석적 우물 스펙트럼, 구면조화함수 점값 표.
- `radial_test.cpp` `SoftCoreAtomMatchesThe3DSolver`의 참조값은 이 프로젝트의 다른
  실행에서 읽은 숫자(외부 유도 없음) → regression lock으로 명시.
- `// RED:` 머리말 54개 파일, `complex_test`의 플래그 이름 주석(계약이 아닌 플래그를 적음).

## 2026-11-07 재검수 — 미해결 항목 (수정분은 git log 참조)

이번 사이클은 GPU 계층(solver/viz/scenario + vkcheck + 디렉터 테스트)을 **clang-18로
컴파일·테스트**할 수 있었다(시스템 Vulkan 헤더/volk/VMA/VkFFT + SPIR-V 헤더용 slangc
스텁; SDL3 app과 Slang 셰이더 컴파일·vkcheck 실행은 제외). 아래는 확인했지만 고치지
않은 항목이다. 우선순위순.

### A. 정확성·견고성
- **[solver] `Lattice2DEngine`/`SpinEngine`의 void API가 제출·복사 실패를 버린다**
  (`submit_and_wait`, `copy_sync` 결과 무시). 판독 쪽은 2026-11-21에 닫았다:
  `Lattice2DEngine::download()`는 `[[nodiscard]] bool`이고(실패하면 `state()`는 staging
  버퍼의 마지막 용도 — psi 업로드·링크 위상·흡수 마스크 — 를 보여 줬다), 2D 디렉터는
  모든 `upload_state`/`readback`/`download` 결과를 보고 실패한 호출 자리에서 CPU로
  내려간다(`Lattice2DEngine::upload()`도 bool). 남은 것: `Lattice2DEngine::step`/`relax`와
  `Engine::step`/`relax_step`/`relax_deflated_step`은 여전히 void라, 래치 없이 실패한
  스텝(one-shot begin 실패) 뒤의 판독은 진행하지 않은 상태를 돌려주고 그 청크의
  sim_time·점유/CAP tally만 나아간다(2D 장면 7곳 공통 — 한 번에 같이 바꿀 것; 지금은
  `device_lost` 래치와 다음 판독이 가려 줄 뿐이라, fence TIMEOUT을 래치에서 떼는 날에는
  반드시 같이 올려야 한다). `Lattice2DEngine`의 `set_lattice`/`set_uniform_field`/
  `set_solenoid`/`set_absorber`는 2026-11-21에 `[[nodiscard]] bool`이 됐고 디렉터는 거부된
  설정에서 GPU 경로를 떠난다. `SpinEngine` 쪽은 손대지 않았다(spins 정확 모드는 손실 뒤
  마지막 화살표의 곱상태로 재시작).
- **[scenario] `selftest_scene_wait_running`이 교체 전 디렉터의 시계로 앵커.**
  `request_scene`은 다음 루프 머리에서야 교체하므로 0번째 폴링은 나가는 장면의
  `sim_time`을 앵커로 잡는다(--selftest-scene에서 앵커가 홉마다 누적, 느린 GPU 장면이
  STALLED 오판 가능, 교체가 지연되면 이전 장면의 진행으로 PASS). 셸에 "요청 장면이
  적용됨" 접근자가 필요(app 수정) — 호출부 중 `"switch-target"`처럼 장면 이름이 아닌
  레이블도 있으니 인자 의미부터 정리.
- **[core] `radial_eigenstate`의 부호 규칙이 u[0]을 본다** — 금지 영역이 깊은 상자에서
  u[0]은 ~e^-270 깊이라 홀수 상태의 부호가 반올림 오차로 정해진다. doublewell은 이번에
  소비자 쪽에서 방향을 고정했다(`DoubleWell1DDirector.PreparesTheLeftWellForEveryBarrier`).
  부호에 의존하는 다른 소비자가 생기면 "최댓값의 1e-6을 처음 넘는 표본" 기준으로 바꿀 것.
- **[app] Release의 WIN32 서브시스템이 `--help`·스펙트럼 표·selftest PASS/FAIL·종료
  코드를 숨김**(cmd/PowerShell에서 실행 시 콘솔 없음, 대기 안 함). `_WIN32`에서
  `AttachConsole(ATTACH_PARENT_PROCESS)` + stdout/stderr 재연결, 또는 headless/selftest용
  콘솔 실행 파일 분리.
- **[app] `init_compute(ctx, device_ok, ...)`의 `device_ok`는 유일한 호출부에서 리터럴
  `true`**(bool trap, 흔적 매개변수) — 제거하거나 실제 값을 전달.

### B. 성능
- **[scenario/core/viz] 2D 표면 장면이 매 배치/프레임 전체를 다시 만든다**: carpet은
  1024² heightfield 전체 재구축 + 직렬 1M 셀 max 스캔(행은 프레임당 ~6줄만 바뀜; 쓰이지
  않던 `track_peak` 스캔은 이번에 제거); `heightfield_surface`는 셀당
  6정점 비인덱스 soup(~113 MB double)을 매번 새로 할당; `upload_mesh`는 스텝 프레임마다
  ~56 MB 임시 interleave 벡터. → 변경 행만 갱신, 인덱스 메시, 버퍼 재사용.
- **[scenario] billiard/qdot/landau(와 corral relax)도 청크마다 512² 전체 GPU↔호스트
  왕복** — 2026-10-09 C의 "스텝마다 전체 상태 왕복"(doubleslit/qpc)에 추가되는 위치.
- **[core] `axis_shear`는 직렬** gather-FFT-phase-scatter로 `fft_detail::strided_line_pass`의
  스레드 패턴을 재구현하지 않음 — 실사용 경로는 CPU fallback의 1회성 `rotate_state`(256³
  ~1 s)뿐.

### C. 테스트·오라클
- **[solver] ctest `VkCheck`는 validation layer를 켜지 않는다**(문서는 이번에 정정):
  vcpkg `validation` feature가 있으면 `VkCheck.validation` 항목에
  `SES_VK_VALIDATION=1`·`VK_LOADER_LAYERS_ENABLE=*validation*`·`VK_ADD_LAYER_PATH` 설정.
- **[viz] 렌더 커널(accum/bloom/compose/occupancy/occ_dilate/shadow/particles)에 GPU
  오라클이 없고 `--dump-frame*` 아크는 아무 이미지나 통과**(문서는 이번에 정정):
  vkcheck에 viz 절, `dump_and_exit`에 장면별 이미지 통계(점등 비율·평균 휘도) 단언.
- **[vkcheck] 회전 배치 리그가 주석보다 ~100배 느리게 돈다**(관성 1/dth → |ω|·dt =
  2e-4 rad/step; lag-by-one 등 주석의 수치가 다른 리그를 설명); **MC 오라클의 1e-3 반올림
  순위 키가 fp32/fp64 정점 오차에 불안정**("both sides round identically" 주석은 거짓).
- **[tests] 계약 문구 불일치**: anderson1d 테스트 머리말·이름("SubEnergy")이 실제 지형과
  다름; `test_util.h`가 존재하지 않는 디렉터 테스트(kTrapBox 고정)를 언급.

### D. 설계·작은 가드 (LOW)
- **[core]** `measure(u, sigma_m)` ↔ `sample_povm_index(psi, sigma_m, u)` 인접 계층에서
  같은 타입 double 두 개의 순서가 반대; `obs_ratio`가 NaN 분모를 정확히 0으로 바꿔 NaN psi가
  E = 0 eV로 보임; `chunk_count`/`parallel_for`가 n ≈ INT_MAX에서 int 오버플로(int64 가드
  불완전); `sampling`의 `cell_and_t`가 double→int 캐스트를 clamp보다 먼저 함(NaN·거대값 UB;
  `nearest_index`는 수정됨, 여기는 범위 밖 점의 보간 가중치 계약부터 정해야 함);
  `rotate_axis`/`MagneticPropagator3D`/`tilted_potential`/`diamagnetic_potential`의 axis
  0..2 전제가 주석뿐; `fft`/`itp`/`rotation`/`sampling`/`measurement`의 `*_detail`이
  export됨; 1D 관측량(`mean_energy`/`mean_momentum`/`energy_variance`)과 `ladder`의
  미분은 호출마다 FFT twiddle 표를 다시 만든다(65 536점에서 호출당 ~0.45 ms —
  harmonic1d 광자 손실 스텝의 ~6 %; 전파기 쪽은 2026-11-21에 표를 멤버로 옮김).
- **[solver]** `EngineKernels`의 32개 (ptr, size) 수동 쌍 + 62개 대입 + fft switch.
- **[viz]** `SceneRenderer` 2.2k줄·~90 멤버, `destroy()`가 29개 메모를 손으로 리셋;
  `create_aux_image`가 `create_storage_image_3d`를 실패 정리 없이 재구현;
  `resize`/`ensure_marker_vbuf`/`ensure_staging`이 성공 전에 메모를 커밋;
  `SwapchainPresenter`에 소멸자 release 없음(복사는 금지됨); `kMaxMarkers`↔`SES_MAX_MARKERS`가
  주석으로만 연결.

- **[viz] 프레젠터**: 자체 펜스 타임아웃 뒤에도 `acquire`/`present`가 아직 대기 중인
  cb·acquire 세마포어를 재사용한다(대기 중 cb에 `vkResetCommandPool`). 획득만 하고 제시하지
  못한 이미지까지 다루는 프레젠터 전용 stall 가드가 필요(공유 `device_lost`로 조기 반환하면
  엔진 쪽 래치에도 UI가 멈춤).
- **[viz/shader]** `bloom_down`의 모서리 탭이 SOURCE 텍셀 반 칸이라 모든 레벨이 2×2 박스;
  `accum.comp`의 fp16 누적 평균은 `kAccumCap = 512`보다 훨씬 일찍 갱신을 못 담아 수렴
  early-out이 수 초 늦게 걸림(전력·GPU 시간); `volume.frag` 자기그림자 투과율을 8스텝 블록
  시작점에서 읽음; R32/R32G32 LINEAR 샘플링이 선택 기능 `FILTER_LINEAR`를 확인하지 않음.
- **[solver/shader]** `spin_born_sample`의 대체값(청크 내 `base+255`, 전역 기본 65535)이
  확률 0인 기저 상태를 고를 수 있음(측정당 ~1e-7..1e-5: 재누적 반올림 차이와 double→float
  `u` 캐스트) → thr을 gtotal 바로 아래로 clamp하고 마지막 비영 진폭으로 대체.
  `project_deposit`은 subgroupSize ≥ 4와 LocalInvocationIndex 연속 subgroup을 가정(미확인);
  가중치는 셰이더가 i0/frac을 다시 계산하고 bin은 CPU 키에서 오므로 `projection.ixx`의
  "fp32 IDENTICAL" 주석은 Vulkan에서 거짓(~1e-4 셀이 한 노드 이동, 허용 오차 안).
- **[solver]** `SpinEngine`: Chebyshev 차수 여유 `ceil(alpha)+24`가 alpha 적응형이 아님
  (잠재), 장(field)이 있을 때 `step(0)`이 짝 없는 반 스윕을 적용. `Lattice2DEngine`: 크기
  변경마다 디스크립터 셋 14개 누수(아레나는 해제 안 함), `allocate_sets`가 null 셋 미확인.
- **[scenario]** Anderson 스페클이 6 bohr CAP 경사와 발사 패킷 아래까지 깔림;
  `collapse_onto`가 `synthesize_into_psi`의 bool을 버림; corral/qdot relax 수렴 판정이 틱마다라
  포획 정밀도(와 corral 원판 절단 주기)가 시간 배율 다이얼에 의존; harmonic1d 고유상태 상향
  cap 판정이 측정 ⟨N⟩과 정수 cap을 비교(짝수 cap에서 cap+1 허용); `collapse_onto` 경로 뒤
  `peak_` 미갱신(최대 10틱 밝기 오정규화).

### E. 스타일·설계·주석 검증분 (2026-11-08)

스타일·주석·modern-C++·보일러플레이트 위주의 LOW/NIT 후보 434건을 파일 단위
배치로 적대적 검증했다: 244건 반박, 190건 유지. 유지분을 HEAD와 다시 대조한 결과
130건은 그 사이클에서 고쳤다(git log). 남은 60건을 같은 결함끼리 묶어 범주별로 57줄에
적었고, 2026-11-20/21에 그중 17줄을 더 고쳐 40줄이 남았다.

**정확성·견고성**
- **[core/shader]** `marching_cubes.ixx` `mc_detail::gradient`와 `mc_emit.comp` `gradient_at`이 벽에서 인덱스만 clamp하고 2h로 나눔 — 벽 한 칸 띠의 법선 성분이 한쪽 차분의 절반(표시 전용) → `heightfield.ixx`처럼 clamp된 축은 h로 나누고 CPU·GPU 동시 수정(vkcheck가 CPU↔GPU 법선 비교).
- **[scenario]** `DoubleSlit2DDirector::transmitted_fraction`은 벽 오른쪽의 순간 norm이라 로브가 CAP(x > 50)에 들어가면 패널 'Transmitted'·타이틀 T가 0으로 떨어짐 → qpc처럼 오른쪽 CAP 흡수 누적 tally로(틀린 `init_compute` 주석은 이번에 정정).
- **[scenario]** `spin_director.ixx` `advect_one`: 컬 반경 √1.4·`kSpFluxR`(≈18.9)인데 재생성 위치 `uni*0.8 − d·kSpFluxR`는 반경 최대 ~34라 재생성의 51-57 %가 구 밖에 놓여 다음 프레임에 다시 무작위 재배치돼 스트릭이 한 프레임 튐(표시 전용) → 재생성을 −d 쪽, d에 수직한 원판(구 안)에서 뽑기.
- **[solver]** `Engine::bridge_roundtrip`이 `scratch_bridge_` 존재만으로 lazy 블록을 건너뜀: `load_set_` 할당 실패 뒤 재호출은 null `load_set_[vol_display_]`을 바인딩(vkcheck 전용 경로) → `ensure_two_center`처럼 조각별 생성, 준비 플래그는 마지막에.
- **[solver/scenario]** `Engine`의 오류 반환 API 중 `initialize`만 `[[nodiscard]]`: `molecule_director`의 `after_step_batch`·`after_reset`이 `set_two_center_potential` 실패를 버려 장치 V가 옛 축에 조용히 남음(`bridge_cpu_state`의 `upload_state`는 2026-11-21에 검사) → `[[nodiscard]]`, 실패 시 `leave_gpu_path()`.

**성능**
- **[app]** `imgui_ui.ixx` `draw_rutherford_panel`의 E/Z와 hydrogen 패널의 E/B 슬라이더가 바뀐 드래그 프레임마다 `set_energy`/`set_z`(256³ 재구축+퍼텐셜 업로드)·`set_efield_e0`/`set_bfield_b`(67 MB `upload_field_tables`)를 호출 → ω 슬라이더처럼 `IsItemDeactivatedAfterEdit`에서 적용(드래그 중엔 UI 값만 유지).
- **[scenario]** `molecule_director.ixx` H2+ `after_step_batch`가 실시간 배치마다 `engine_.wait_async()`와 블로킹 `two_center_forces`/`set_two_center_potential`을 돌려 정지 회전자(부팅)에서도 compute/render 겹침을 잃는다 → 힘 판독·회전자 전진을 다음 `run_frame`의 `wait_async` 뒤로(`RotorEhrenfest`로 재검증).
- **[scenario]** `base_director.ixx` `superpose_into_psi`·`project_manifold_out`이 멤버마다 `TransientState`(134 MB 새 버퍼 + `release_state`의 `vkDeviceWaitIdle`)를 써 91상태 시드·부분측정 재구성·집단 점프에서 할당/idle 최대 91회 → `create_scratch_state` 버퍼 하나에 `synth_over`로 재합성(hydrogen MCWF처럼).
- **[scenario]** `molecule_director.ixx` H2+ `prepare(k)`→`start_flush(k)`가 선택마다 하위 멤버 k개를 직렬 256³ `synth_member`로 다시 합성·업로드한다(k=23이면 ~3 GB 보유; 합성 자체는 2026-11-20에 병렬화, 불완전 세트는 플러시를 시작하지 않게 수정) → 같은 축의 멤버 버퍼를 캐시(VRAM 보유와의 절충은 결단 필요).
- **[scenario]** 2D 패널 판독(corral `confinement`, billiard `avg_center_fraction`, doubleslit `transmitted_fraction`, qdot `energy_meas`)이 일시정지 중에도 매 프레임 512²를 직렬 스캔(셀당 `std::hypot`/`stadium_sdf`, 프레임당 수 ms) → psi_가 바뀐 배치 뒤 한 번 계산해 캐시하거나 `parallel_sum`으로.
- **[shader]** `fft_line.comp`이 스테이지마다 스레드당 fp32 `cis` twiddle을 새로 계산(256점 라인당 1024회, 드라이버 sin/cos 정밀도에 기대지만 주석 없음)하고 `record_shear`의 역FFT가 conj→FFT→conj라 `magnetic_step`이 스텝당 전격자 conj 패스 12회를 더함 → 측정 후 twiddle 테이블 + 부호 매개변수 역FFT로 conj 패스 제거, 정밀도 주석 추가.
- **[tests]** `rotor_test` `quarter_turn`이 kick마다 `regularized_coulomb_potential`(셀·중심마다 `sine_integral`, 32³에서 65,536회)을 다시 만들고 `kick()`이 새 위상 테이블을 할당 — ~11.6k회 재구축이 F의 RotorEhrenfest 50 s의 주원인 → `band_limited_coulomb`의 1D 반경 테이블(보간)로 퍼텐셜을 만들고 위상 버퍼 재사용.

**테스트·오라클**
- **[tests]** `molecular_seed_test`의 `SigmaGIsEvenAndNodeless`는 노름·x=0 평면 가중치만, `PiUyIsOddUnderYReflection`은 j=16 마디 평면만 보아 이름의 짝/홀 패리티를 검사하지 않음(y-짝이며 y=0에서 0인 함수도 통과) → `SigmaUIsOddUnderXReflection`의 거울 루프로 패리티 단언(`molecular_orbital_seed` 삭제 시 불필요).
- **[vkcheck]** corral의 평면 GPU relax 경로(512²×1, m* = 0.38 테이블의 `relax_step`/`relax_deflated_step`)에 오라클 없음 — `check_engine_relax`/`_deflation`은 8³ 입방·m = 1만 검사(디렉터 주석은 정정됨) → `check_engine_planar_mass` 격자로 relax·deflation vs `ImaginaryTimePropagator3D` 검사 추가.

**설계·API 위생**
- **[app]** `imgui_ui.ixx` `UiState`의 `efield`/`bfield`/`time_scale`/`ru_e`/`ru_z`는 모든 읽기 직전에 디렉터 진실로 덮어써져 초기값(0/0/1/25/79)이 한 번도 쓰이지 않는데 부팅 미러처럼 보임 → 각 draw 함수의 지역 변수로 옮기고 `UiState`에서 제거.
- **[core]** `bench/gen_h2plus_atlas.cpp` 템플릿이 생성하는 `ses.h2plus_atlas_data`에 안 쓰는 `<cmath>/<cstddef>/<vector>`와 `export import ses.spheroidal`이 남고, `h2plus_atlas_loader`는 `H2plusOrbital`을 이 재export에 암묵 의존 → 템플릿에서 빼고 재생성, 로더에 `export import ses.spheroidal;`.
- **[core/scenario]** `spins_director.ixx` `measure_now`의 CPU 정확 분기가 회전·`exact_measure_z`×16·역회전을 디렉터에서 조립(주석은 "축과 u만 고름", 축 계산은 `SpinEngine::measure_exact` 복사)하고 GPU 결합 Born 샘플러는 CPU 쌍둥이 없이 멱등성만 검사 → `ses.spinexact`에 결합 추출 함수 추가·디렉터가 호출, vkcheck는 같은 u로 비트열 비교.
- **[scenario]** `hydrogen_director.ixx` `upload_field_tables`의 메모 앞 `engine_.wait_async()`는 중복(`set_potential`→`upload_raw`가 먼저 드레인)이고 주석이 말하는 'upload_raw 순서 없음' 위험은 이미 닫혔다; 메모 적중(Reset)에도 드레인 → 호출과 주석 삭제.
- **[scenario]** `molecule_director.ixx` 두 씬이 `set_geometry`/`set_parameter`를 no-op으로 덮고 호출자도 없어 base 본문·`apply_geometry`·`geometry_parameter`/`clamp_parameter`/`geometry_changed` 훅·H2+ 'stretched 6.0' 프리셋과 `scenario.ixx` `MoleculeApi` 노브 4개가 죽은 코드 → 삭제.
- **[scenario]** `molecular_seed.ixx`의 `molecular_orbital_seed`/`MolOrbital`은 테스트 밖 사용처가 없는 데드 코드(`molecule_director`는 `random_molecular_seed`·`ladder_seed`만 씀)이고 결합축 x를 가정하나 H2+ 씬은 핵을 (0,0,±d)·회전자 축 z에 둔다; 그런데도 `molecular_seed_test` 4개(32³×800스텝 relax 3회 포함)가 고정 → 함수·열거형과 해당 테스트 삭제(쓸 계획이면 결합축 인자).
- **[scenario]** `ScenarioDirector::mark_display_dirty()`는 순수 가상 훅인데 app 호출부가 없고(7개 패밀리 구현) 유일한 호출은 harmonic1d가 상속한 Line1D 구현을 부르는 것이며 BaseDirector 판은 `mc_dirty_`도 세우지 않음 → 인터페이스에서 빼고 쓰는 디렉터의 비가상 헬퍼로.
- **[scenario]** `carpet1d_director.ixx` `Carpet1DDirector`가 `init_compute`를 덮지 않아 `Lattice2DDirectorBase::init_compute`가 쓰지 않는 `Lattice2DEngine`(파이프라인 7개+24셋 아레나)을 만들고 `gpu_step`/`gpu_relax`는 호출자의 `gpu_active()` 확인에 기댄다 → carpet은 엔진 없는 `init_compute`, 두 헬퍼에 가드.
- **[scenario]** 2026-10-09 D의 데드 fp16 'atlas precision'은 로그만이 아님: `gpu_synthesize`는 fp32 고정 상태(kS1·kP2X/Y/Z)로만 불려 `choose_state_precision`(`ses.vram_budget`+테스트 4개)·`vram_probe`·`synthesize_state_half`·`free_vram_bytes` 인자(hydrogen만 읽음)가 로그 한 줄만 구동 → 체인째 제거.
- **[scenario]** corral `do_steps`(`int left = 4 * n`)와 qdot `do_steps`(`gpu_relax(4 * n)`)가 relax에 숨은 4× 스텝 배율을 둠 — ARCHITECTURE의 "다이얼이 유일한 배율" 계약 위반(2026-10-09 D spins 8/20과 같은 결단) → 배율을 `steps_per_tick`으로 옮기거나 계약에 relax 예외를 명시.
- **[shader]** `flow_velocity.comp`은 `jc / max(rho, 1e-12)` 뒤 `vmax` clamp, `ses::bohmian_velocity`는 rho ≤ 1e-12에서 정확히 0·clamp 없음(`BohmianVelocityGuardsNodes` 고정) — 향후 오라클(2026-10-09 B)이 가드를 특례 처리해야 함 → rho ≤ 1e-12에서 0을 쓰고 vmax clamp는 표시 전용이라고 머리말에 명시.
- **[shader]** `volume.frag.slang` empty-space skip의 `/ 32.0`이 호스트 `kOccSize`(`vk_render.ixx`)를 베이크 define 없이 복제(상호 참조 주석은 이번에 추가) — skip은 한 occupancy 셀(occ_dilate halo) 이하일 때만 보수적이라 `kOccSize`만 바꾸면 광선이 구름을 건너뜀 → `occ_tex.GetDimensions`로 셀 크기 유도(또는 `-DSES_OCC_SIZE`).
- **[solver]** `Engine::set_relax_tables`의 흔적 매개변수 `cell_volume`이 모든 판독이 쓰는 `cell_volume_`를 덮어씀(fused finalize의 `renorm_ubo_`는 `initialize`의 grid dV 유지)이라 다른 값이 오면 GPU 재정규화와 호스트 통계의 dV가 갈림; 호출부는 모두 grid dV를 넘김 → 매개변수 제거.
- **[solver]** `vk_engine.ixx` `run_step_body`가 `record_kin_body`의 FFT·kin·IFFT 체인을 VkFFT/수작업 두 분기 모두 복사(kin 커널·셋만 다름), 한쪽만 고치면 `step`과 driven/magnetic/relax 경로가 갈라짐 → `record_kin_body(r, kin_k, kin_set)`로 매개변수화해 두 반 킥 사이에서 호출(디스패치·배리어 순서 동일).
- **[viz/app]** `SceneRenderer::initialize/resize/render`·`SwapchainPresenter::present`에 `[[nodiscard]]`가 없고 `main.cpp` `render_scene_offscreen`이 `render(in)` 결과를 버려 overlay/marker 할당 실패 시 이전 프레임이 무언으로 남음 → `[[nodiscard]]`(멱등 `acquire()` 제외) + 실패 시 stderr 보고.
- **[viz]** blit SPIR-V만 `render_blobs()` 밖: `app/src/main.cpp`가 `blit_{vert,frag}_spv.h`를 텍스트 include해 raw (ptr,size)로 `SwapchainPresenter::init`에 넘기고, 이 때문에 ses_viz가 생성 헤더 디렉터리를 PUBLIC으로 노출 → blit을 `render_blobs`로 옮기고 `init`은 `ses_vk::Blob`, 디렉터리는 PRIVATE.
- **[viz/shader]** `vk_render.ixx` `VolumeUbo`와 `solver/shaders/viz_ubo.slang` `Ubo`의 `proton_center`/`proton_color`/`proton_radius`는 어느 스테이지도 읽지 않는 죽은 필드로 바이트 계약만 흐림(주석은 정정됨) → 두 미러에서 함께 삭제하되 std140 패킹용으로 `proton_radius` 자리에 pad float를 두고 셰이더 재베이크.

**빌드·문서·주석**
- **[build]** `vk_render.ixx` `kAccumCap = 512`가 `viz/CMakeLists.txt` `_ses_viz_accum_cap`의 손 복제(어긋나면 early-out 임계≠셰이더 cap)이고 `-DSES_MAX_MARKERS`는 `volume.frag`에만 전달 → `target_compile_definitions(ses_viz …)`로 호스트 상수를 같은 CMake 변수에서 받고 모든 `viz_ubo` importer에 -D 전달.
- **[build]** `app/CMakeLists.txt` `SES_ARC_TESTS`가 41개 아크를 `kArcSpecs`와 따로 손으로 나열(대조 없음; 개명 시 po 오류 모달이 ctest를 TIMEOUT(600 s, benzene-ring·benzene-pi는 1200 s)까지 막음)하고 `enable_testing()`이 `SES_BUILD_TESTS`에 묶여 OFF면 0개 등록에도 'registered' 출력 → `file(STRINGS)`로 `kArcSpecs`에서 생성, OFF면 `FATAL_ERROR`.
- **[build]** `.vscode/launch.json` F5 구성이 `linux-clang22`(`linux-release` 상속, `CMAKE_BUILD_TYPE=Release`) 바이너리를 gdb로 띄우나 어떤 CMake 파일·프리셋도 `-g`를 넣지 않아 DWARF가 없음 — 소스 중단점·지역 변수를 볼 수 없음 → `RelWithDebInfo` 프리셋(예: `linux-clang22-dbg`)을 추가해 launch/tasks를 그쪽으로.
- **[build]** `CMakePresets.json` `linux-clang22` description은 AOCC(clang-17 기반)가 constexpr `std::complex` 산술을 못 해 `complex_test`가 실패한다고 하나, `complex_test.cpp`는 clang+libstdc++에서 그 고정값을 `const`(런타임)로 돌려 현재 트리에선 그 실패가 불가 → 실제 사유로 고치거나 그 문장 삭제.
- **[build]** `vcpkg.json`의 `vulkan-loader`는 어떤 타깃도 링크하지 않음(volk가 런타임에 시스템 로더를 열고 `Vulkan::Vulkan`은 주석으로 금지) → 삭제하거나, 포트가 전이적으로 끌어온다면 남기되 `$comment`로 이유를 적을 것.
- **[build]** viz 전용 `viz_ubo`·`viz_util`이 `solver/shaders`에 있고 `ses_bake_shader`는 모든 베이크를 모든 모듈에 DEPENDS → viz 모듈 수정이 solver 커널 전부를(`complex` 수정은 viz 전부를) 재베이크하고 `bin2h.cmake`의 무조건 `file(WRITE)`로 `engine_blobs.ixx` importer까지 재컴파일 → 모듈을 계층별로 나누고, 내용이 같으면 헤더 미갱신.
- **[docs]** `README.md` validation layer 절은 Windows cmd `set` 줄과 `x64-windows-static\bin` 경로뿐(Verification 절도 'as above'로 참조)이라 Linux 레시피가 없음 → vcpkg 포트의 Linux 매니페스트 경로를 확인해 `SES_VK_VALIDATION`·`VK_ADD_LAYER_PATH`·`VK_LOADER_LAYERS_ENABLE` `export` 블록 추가.
- **[tests]** `emission_test` PhotonSampling 머리말과 `fft_test` `deterministic_signal` 주석이 문서에 없는 "repo no-RNG rule"을 인용하고 PhotonSampling을 유일한 예외라 하나 `mcwf_test`·`spin_test`·`spinlattice_test`도 고정 시드 `std::mt19937`을 쓴다 → 규칙(고정 시드 허용)을 `TDD_RULES.md`에 명문화하거나 두 주석의 인용 삭제.
- **[viz]** glass-shell `marker_pipe_` 드로우는 `in.cloud` 게이트 없이 Cloud에도 그려지고, Cloud에서는 그 앞에 depth를 쓰는 패스가 없어 안개 없이 raymarch 구 위에 얹힌다(`Marker`·`ensure_marker_vbuf`·`SceneMarker` 주석은 이 동작대로). 껍질 알파와 색은 공의 opacity를 곱한다(정점 속성, `ses::glass_shell`이 `marker.frag`의 거울): 다이얼 0에서 공과 껍질이 함께 사라지고, opacity 1인 마커(벤젠 외 모든 씬)의 껍질은 전과 같다 → Cloud에서 껍질을 뺄지는 시각 판단.

## 2026-12-05 벤젠 Excite 사다리 — 미해결 항목 (수정분은 git log 참조)

벤젠 패널(뷰 전환·안개·원자 구 투명도)과 12상태 Excite 사다리(재시작 Lanczos
`ses.krylov` + 거울 섹터 정제)를 넣으며 적대적 검수에서 확인했지만 고치지 않은 항목.

- **[solver/scenario]** `Engine::inner_with_psi`·`add_state_into_psi`·`scale`·`copy_into_psi`는 실패를 반환하지 않는다(one-shot begin 실패는 `device_lost`도 래치하지 않음). `MoleculeDirectorBase::project_out`·`combine_basis`가 그 위에 서 있어 그 실패는 다음 norm 판독까지 조용히 지나가고, 디렉터의 relax 실패 분기(`stop_chain`·`cancel_relax` 복원)는 폴트 계약이 없어 무검증이다(`run_relax_batch` 주석이 이 항목을 가리킴) → 네 연산에 `[[nodiscard]] bool`, 디렉터는 `fail()` 보고, `DeviceContext::fault`로 겨눈 vkcheck 계약.
- **[scenario]** 사다리 relax 중에는 Surface 뷰를 거부한다(Tab 무시, 패널 버튼 비활성, `--selftest-benzene-ring`이 고정): psi가 대부분 직교화된 작업 벡터이고 표면 버퍼를 relax 테이블에 내주기 때문. 이 변경 전에는 ITP relax 중 Tab을 받았다 → 유지하거나, 재시작 벡터 구간(`!orthogonalized()`)에서만 허용.
- **[scenario]** 코어 밴드 6상태는 폭 ~1 mHa인데 허용오차 1e-3·블록 τ = 0.5의 분해능은 ~4 mHa라 밴드 안 멤버를 가르지 못한다: 라벨은 `C 1s core k/6`, 순서는 에너지순이 아니라 발견순(거울 섹터 정제가 섹터 사이 혼합은 막지만, 코어가 둘씩 든 두 섹터 (+,+,+)·(−,+,+) 안의 2×2 회전은 통과) → 멤버별로 가르려면 더 긴 블록(격자에서 정확한 대칭은 거울 3개 D2h뿐이라 D6h 섹터 사영은 근사).
- **[scenario]** `Reset (R)`이 캐시된 사다리 상태를 두 체인 모두 버린다(`after_reset`→`free_state_buffers`, σ 12 + π 6; σ 12상태를 다시 오르는 데 ~310 s, 18상태 전부는 진단 실행 한 번에 997 s(부팅 포함)) → Reset은 psi만 되돌리고 캐시는 geometry 변경에서만 버릴지 결단.
- **[app]** `main.cpp` `scene_static`(누적 프레임 키)이 마커 필드(위치·반지름·색·opacity)를 하나도 비교하지 않는다. 벤젠은 오버레이 곡선이 있어 누적이 꺼져 있으므로 잠복이나, 오버레이 없는 씬이 opacity 다이얼을 얻으면 누적이 켜진 정지 장면에서 바뀐 마커가 누적 평균에 프레임당 1/n로만 섞이고, 누적이 `kAccumCap`(512)에 이른 뒤에는 프레임을 다시 그리지 않아 화면에 닿지 않는다 → 키에 마커 필드 추가.
- **[viz/tests]** 반투명 마커 합성(`volume.frag.slang` 레이어 목록 `kMaxLayers = 8`, `marker_col.w`)에 픽셀 수준 계약이 없다: 검증은 `--dump-frame` BMP를 눈으로 본 것뿐이다(`--selftest-benzene-shell`의 프레임 판독은 Surface 뷰의 유리 껍질만 잰다) → 같은 판독(`grab_frame`·`changed_pixels`)으로 Cloud 뷰 구 중심 픽셀의 opacity 1 / 0.5 / 0 단언.
- **[app]** `--selftest-trapdecay`가 P5000에서 벽시계 경계에 걸려 불안정하다(이 변경과 무관: 변경 전 프로덕션에서 2026-12-04 실패, 2026-12-05 통과, 2026-12-06 4회 중 0회 통과; 같은 날 변경 트리는 8회 중 1회): 아크가 `set_time_scale(kTimeScaleMax)`를 부르지 않고 30 s 벽시계 창에 기대는데 첫 허용 점프가 211번째 추첨이고 실패한 실행의 창 안 추첨은 ~187회 → 명시적 페이싱 + 시뮬레이션 시간 창.
- **[core/scenario]** 사다리 계단 k의 잔차는 같은 체인의 아래 계단들을 디플레이트한(π 체인은 z-짝수 부분도 덜어낸) 연산자 P U P의 것이다: 아래 계단 하나가 허용오차를 놓쳐 혼합이면, 위 계단의 잔차가 작아도 H의 고유상태라는 보증이 아니다. 지금은 라벨의 판정 상속(`track_certified`: 같은 체인에서 놓친 계단과 그 위 전부가 `~unconverged`; π 체인은 σ 계단을 디플레이트하지 않으므로 σ의 판정을 물려받지 않는다)으로 표시만 보수적으로 한다. `MoleculeApi::converged(k)`는 그 계단 자신의 플래그만 읽는다 → 계단마다 디플레이션 없는 탐침 블록(U 한 블록 뒤 ‖(U − θ)ψ‖)으로 직접 재면 상속 없이 계단별 판정이 된다.
- **[scenario]** 허용오차를 놓친 계단은 다시 이완할 길이 없다: `prepared`로 캐시돼 이후 요청은 `show_cached`만 타고, `Reset (R)`은 18상태(σ 12 + π 6)를 모두 버린다 → 플래그된 계단에 한해 캐시 상태에서 재시작하는 재이완을 둘지 결단(같은 체인에서 그 위 계단의 캐시는 함께 버려야 함).
- **[scenario]** `cancel_relax`의 복원 분기(직교화 구간에서 끊기면 psi를 q_0로 되돌리고 `show_device_psi`로 화면을 갱신)는 게이트가 없다: `--selftest-benzene-ring`은 막 시작한 relax(첫 Reduce 전, 복원 없음)를 키 1과 M으로 끊는 경우만 지나고, 아크는 시퀀서 phase를 겨눌 수 없다 → `MoleculeApi`에 작업 벡터 여부 탐침을 두고 직교화 구간에서 키 1 → `shown() == -1`·real time 후 norm 보존·화면 peak 갱신을 단언.
- **[scenario/tests]** 디렉터가 사다리 판정을 순수 함수에 잇는 배선은 상시 게이트가 없다: 라벨(`orbital_name`)이 `track_certified` 대신 그 계단 자신의 플래그만 읽어도(다른 벤젠 아크는 라벨을 읽지 않고, `--selftest-benzene-pi`가 읽는 π 1..3 이름은 세 계단 모두 수렴하는 실행이라 상속 판정과 자기 플래그가 같은 이름을 낸다), `complete_relax`가 `converged_`를 늘 참으로 적어도(실제 실행에는 허용오차를 놓친 계단이 없음), `advance_chain()`이 `next_relax`를 거치지 않고 진행 중 제외 없이 트랙의 가장 낮은 미준비 계단을 골라(예: 트랙 구간에 `ladder_next`) 날고 있는 계단을 다시 시작해도(같은 계단의 재시작은 API로 보이지 않음; `next_relax` 안의 제외 `next + t.base == target`을 지우는 변이는 유닛 `LadderTrack.ChainOrderStaysOnTheTrack`이 잡는다) 유닛·아크가 모두 통과한다. 아크가 고정하는 것은 아크가 이완한 계단(σ 1..8, π 1..3)의 `converged(k)`가 참이라는 것(놓친 계단이 없으니 `converged_`를 무시하고 `prepared(k)`만 돌려주는 `converged(k)`도 통과한다), 체인이 트랙 안에서 맨 아래 미준비 계단부터 요청한 계단까지 차례로 오른다는 것과 그 트랙 한정(π 요청이 σ 계단을 이완하지 않음: 트랙을 버린 `next_relax`·`ladder_next`는 `--selftest-benzene-pi`에서 죽는다), 그리고 그 아크가 보는 수렴한 π 1..3의 이름(`pi k`)이다(진행 중 제외는 어느 아크도 겨누지 않는다) → 계단 하나를 미수렴으로 끝내는 폴트 심 아크, relax 시작 횟수 탐침.
- **[core]** `ritz_energy`·`KrylovSequencer::energy()`·`KrylovPlan::step`·`KrylovSequencer::column()`·`dominant_mirror_sector`는 프로덕션 호출자가 없다(디렉터는 `cmd.column`과 캡처한 상태의 `<H>`를 쓰고, `step`은 `energy()`만 읽는다). 커밋된 유닛 테스트(2902e19)가 계약으로 고정하고 있어 남겼다 → 지우려면 그 단언을 고치는 `test:` 커밋이 먼저(사용자 결정).
- **[app]** 일시정지 중 Excite나 행 클릭이 relax를 시작하면 seed가 화면에 오르고 relax는 선 채로 남는다: 스텝은 `tick()`만 공급하는데 일시정지는 `tick()`을 건너뛰고, 패널에는 일시정지 표시가 없다(이 변경 전의 `Ground (2)`도 같았다; 재개·키 1로 풀림, De-excite로는 캐시된 계단이 있을 때만) → Pause 버튼 라벨에 상태 표시, 또는 일시정지 중 relax 시작을 거부할지 결단.
- **[app/scenario]** 패널 행 상태를 ImGui 글루가 `MoleculeApi` 판독(`prepared`·`pending`)과 순수 술어 `awaits_relax`(같은 체인에서 `k <= pending`이면 대기 중인 계단까지 전부 `relaxing...`)로 정한다 → `LadderCursor` 위의 순수 행 상태 질의(cached / relaxing / queued / idle)를 `state_ladder.ixx`에 두고 `MoleculeApi`로 노출, 패널은 출력만.
- **[scenario/core]** 디렉터에 남은 판정 가능한 식 셋: `run_steps`의 log-gain 환산(`-E * dtau`, 엔진 `relax_step`의 `E = -ln(norm^2) / (2 dtau)`의 역), `mirror_purity`(세 축 |parity|의 최소), `core_proximity`의 최대 전하 핵 고르기. 첫째는 아크의 real-time fidelity가 간접으로만 잡는다 → `ses.krylov`·`ses.observables`의 순수 함수로 내리고 유닛 테스트.
- **[scenario]** 고리 쌍 안의 순서(아래 멤버 먼저)는 측정 결과일 뿐 코드가 보증하지 않는다: `lowest_mirror_sector`는 첫 사이클 Ritz 벡터에서 몫이 `kSectorFloor` 이상인 섹터 중 성분의 <H>가 가장 낮은 섹터를 고르고 그 선택은 이후 바뀌지 않는다. 같은 섹터의 다른 준위가 그 평균을 쌍 간격(σ 16·9.5, π 3.8·4.3 mHa)보다 더 올리면 위 멤버가 먼저 나온다(둘 다 고유상태이고 표시 에너지는 참, 목록 순서만 어긋남). 측정된 사다리는 σ 두 쌍과 π 두 쌍(e1g, e2u) 모두 아래 멤버가 먼저다(2026-12-07 진단); π의 첫 쌍은 `--selftest-benzene-pi`가 오름차순을 단언한다. 스냅을 뺀 진단 실행에서는 π 두 쌍 모두 위 멤버가 먼저 나왔다(17·23 µHa 위; 아래 C6 절 3번) → 순서가 계약이면 쌍을 다 찾은 뒤 에너지순 재배열, 또는 아크에서 아직 단언하지 않은 쌍마다 오름차순 단언(E(8) < E(9), E(10) < E(11), E(π 4) < E(π 5); 실행 시간 증가).

## 2026-12-07 벤젠 π 체인·유리 껍질 다이얼 — 미해결 항목 (수정분은 git log 참조)

유리 껍질을 opacity 다이얼에 잇고(다이얼 [0, 1]) z-홀수 체인(π 6계단)을 넣으며
측정·검수에서 확인했지만 고치지 않은 항목.

- **[scenario/perf]** π 계단의 Deflate 명령(시드에 한 번, 블록 250 스텝(τ = 0.5)마다, 끝의 FinalDeflate)은 CPU 왕복이다(`keep_z_parity`: 256³ psi 판독 → `project_mirror_parity` → 업로드): z-짝수 부분의 더 깊은 상태(코어 밴드)가 fp32 잡음에서 블록마다 e^{(E_rung − E_deep) τ}로 다시 자라므로 매 블록 덜어내야 한다. `--selftest-benzene-pi`(π 1..3 이완 + real time 유지) 한 번이 207 s(게이트 실행; 테스트 빌드와 겹친 앞선 개발 실행은 269 s), π 1..6 이완은 부팅·프레임 덤프 포함 382 s(그림 진단 실행 한 번, 처음 ~1분은 CPU 검산과 겹침) → 엔진에 z 거울 패리티 커널(psi ← (psi ± psi(x, y, −z)) / 2, 셀 k ↔ (n − k) mod n)을 두면 왕복이 사라진다.
- **[tests]** `--selftest-benzene-pi`는 π 1..3(a2u, e1g 쌍)만 고정한다. π 4..6은 진단 실행의 측정과 독립 검산뿐이다(e2u 쌍 (−,−,−)·(+,+,−), b2g (−,+,−); 아래 C6 절의 표) → 아크를 π 6까지 늘릴지 결단(실행 시간 증가).
- **[app/scenario]** E/D는 대기 중인 꼭대기의 체인, 없으면 화면 상태의 체인을 걷고, 둘 다 없으면 σ를 걷는다(`BenzeneDirector::excite`). 숫자 키 2..9는 σ 계단 1..8뿐이라 π 체인에는 패널 목록 클릭으로만 들어간다 → 체인 전환 키를 둘지 결단.
- **[viz]** `ensure_marker_vbuf`는 업로드가 성공하기 전에 캐시 키(`marker_cached_`·`marker_cached_count_`)와 `marker_vertex_count_`를 적는다(이 변경 전부터): `upload_device_vbuf`가 실패하면 그 프레임은 false지만 다음 프레임은 키가 같아 true이고, 드로우 가드는 버퍼 핸들이 아니라 `marker_vertex_count_ > 0`을 보아 null(`vmaCreateBuffer` 실패) 또는 내용 미정(스테이징 실패, 또는 `device_lost`를 래치하지 않는 one-shot begin 실패) 정점 버퍼로 그린다(one-shot의 end·submit·fence 실패는 `device_lost`를 래치해 다음 `render`가 첫머리에서 돌아간다). `ensure_staging`도 옛 버퍼를 지운 뒤 생성이 실패하면 `staging_bytes_`가 옛 크기로 남아, 다음의 같거나 작은 요청이 true를 받고 null 매핑에 memcpy한다. 다이얼 값이 바뀔 때마다 정점 버퍼를 다시 만들므로 이 경로를 타는 빈도는 늘었다 → 키 기록은 업로드 성공 뒤로(실패면 `marker_cached_count_ = -1`), `ensure_staging`은 destroy 직후 `staging_bytes_ = 0`; 계약은 렌더러(`SceneRenderer`)를 띄우는 하니스에서 `DeviceContext::fault.begin`으로(앱 셸에는 `arm_begin_fault`가 있다; `sesolver_vkcheck`는 `SceneRenderer`가 든 `ses_viz`를 링크하지 않고, `vmaCreateBuffer`·`create_host_buffer` 실패는 `FaultInjector`에 플래그를 새로 둬야 겨눌 수 있다).
- **[scenario]** 벤젠 핵은 격자점에 스냅된다(`snapped_ring`→`snap_to_grid`): h = 3/32에서 C0·C3는 반지름 2.6250 bohr(28h), 나머지 넷은 2.6048 bohr((±14h, ±24h))라 C–C 결합이 2.6250 둘·2.6048 넷인 D2h 찌그러짐이다(H 반지름 4.6875 대 4.6631). `centers()` 주석의 이유("lattice-snapped for bare-cell regularization")와 패널 상태 줄 장면 제목(`title_suffix`)의 "regularized cells"는 셀 정규화 시절의 것이다: 지금 퍼텐셜은 대역제한 Coulomb(`band_limited_coulomb`; 그 주석은 Z = 1, h = 0.31에서 에그박스 0.27 mHa)이고, `snap_to_grid` 주석이 드는 이유는 격자마다 재현되는 on-point 에너지다(Z = 6, h = 3/32에서 스냅을 빼면 C 1s가 핵의 격자점 어긋남에 따라 16 mHa 갈린다; 아래 C6 절). 같은 제목의 "uniform ring (the X-ray geometry)"는 위 D2h 찌그러짐과 어긋난다. `krylov_plan` 주석은 σ 고리 쌍 분열(16·9.5 mHa)을 스냅 탓으로 적는다: 스냅을 뺀 진단 실행에서 0.70·0.66 mHa로 줄어 맞다 → 주석·제목을 고칠지, 스냅을 뺄지(아래 C6 절 3번)는 사용자 결정.

### 2026-12-07 Gemini의 C6 제안 검토 (사용자 판단 대기)

질문: 지금 상태는 모두 법선축 각운동량이 0인가, 이산 회전 대칭으로 더 넣을 모드가 있는가.
제안: 키랄 ψ±, z-홀수 π 밴드(이번에 넣음), 중첩 (m = +1)+(m = +2)·(m = 0)+(m = 3),
B_z(수소 씬의 three-shear), 격자 D2h에 의한 쌍 분열과 맥놀이, π 쌍이 덜 갈라짐.

측정: 진단 실행 한 번(2026-12-07, 18계단 모두 수렴). 섹터 = x→−x, y→−y, z→−z
거울 패리티, 탄소는 θ = k·60°, C0가 +x 위. 코어 1..6의 섹터는 a1g + e1u + e2g +
b1u(원자 중심 m = 3)의 합과 같다. 독립 검산: 같은 격자 간격·스냅된 핵·대역제한
Coulomb를 CPU에서 따로 푼 거울 섹터 LOBPCG(상자만 ±7.5×±7.5×±3.75 bohr)가 π 1..6
에너지를 11 µHa, 계단 7..11을 51 µHa 안에서 재현했다.

| 계단 | E (Ha) | 섹터 | D6h |
|---|---|---|---|
| 7 | −15.557987 | (+,+,+) | a1g |
| 8, 9 | −15.416558, −15.400306 | (−,+,+), (+,−,+) | e1u, 분열 16.25 mHa |
| 10, 11 | −15.124310, −15.114810 | (−,−,+), (+,+,+) | e2g, 분열 9.50 mHa |
| 12 | −14.914203 | (+,−,+) | b2u: m = 3, 결합 중심(sin 3θ) |
| π 1 | −14.404764 | (+,+,−) | a2u |
| π 2, 3 | −14.344664, −14.340818 | (−,+,−), (+,−,−) | e1g, 분열 3.85 mHa |
| π 4, 5 | −14.225322, −14.221015 | (−,−,−), (+,+,−) | e2u, 분열 4.31 mHa |
| π 6 | −14.159579 | (−,+,−) | b2g: m = 3, 원자 중심(cos 3θ) |

스냅을 뺀 진단 실행 한 번(핵을 정확한 육각형, 반지름 2.63·4.69 bohr에 두고 나머지
같음, 18계단 모두 수렴): 쌍 분열이 σ e1u 16.25 → 0.70, e2g 9.50 → 0.66, π e1g 3.85 →
0.017, e2u 4.31 → 0.023 mHa로 준다(독립 검산 π 0.021·0.024 mHa, 어느 멤버가 아래인지도
같음). 모든 계단이 +58.5..+90.1 mHa 오른다. 코어에서는 그 대부분이 스냅된 고리(반지름
0.05..0.96% 작음)가 제 크기로 돌아간 몫이다: 다른 11개 핵이 탄소 자리에 만드는 점전하
퍼텐셜이 C0·C3 자리 +62.5, 나머지 넷 +63.8 mHa 오르고, 격자점에서 0.05h인 C0·C3의 코어
조합이 스냅된 코어 밴드보다 +63.6..+64.6 mHa 위다(나머지 계단은 고리 크기 몫과 격자점
어긋남 몫을 가르지 않았다). 코어 밴드 폭은 0.92 → 16.3 mHa로
벌어진다: 섹터 구성으로 보아 C0·C3의 1s 조합 둘이 나머지 넷보다 16 mHa 깊다(C0·C3는
격자점에서 x로 0.05h, 나머지 넷은 y로 0.29h 떨어진다; 정확한 육각형에서 여섯 탄소는
기하로 동등하니 이 차이는 이산화(격자·상자) 몫이다).

판정:
- ⟨L_z⟩ = 0: 맞다(L_z = 0, 곧 m = 0이라는 뜻은 아니다: 쌍의 멤버는 +m과 −m이 1:1로 섞인 정상파다). 계단은 실수 시드를 실수 연산으로 이완한 실수 상태(fp32 반올림 안에서)라 ⟨L_z⟩ = 0이다. D6h라면 쌍이 축퇴해 ψ± = (ψ_a ± iψ_b)/√2도 정상상태지만, 여기서는 쌍이 갈라져 ψ±의 ⟨L_z⟩가 L₀ cos(ΔE t)로 +L₀과 −L₀ 사이를 오간다(주기 2π/ΔE: e1u 387 au, e2g 661 au, e1g 1634 au, e2u 1459 au). L₀ = |⟨ψ_a|L_z|ψ_b⟩|는 m이 아니다: 독립 검산의 고유상태로 재면 e1u 0.49, e2g 0.58, e1g 0.46, e2u 0.53이다(핵 위치 육각형의 Hückel–London 추정 (2A|β|/3) sin(πm/3)은 π 둘 다 0.63..0.64로 17..37% 크다).
- 쌍 분열의 원인: Gemini는 격자에서 정확한 대칭이 D2h뿐이라 쌍이 갈라진다고 하며 그 이유로 ±x축 탄소 2개와 대각선 탄소 4개의 스내핑 오차 차이를 들었고, π 쌍이 덜 갈라지는 이유로 '핵 스내핑 오차를 거의 타지 않으므로'를 들었다. 측정은 원인이 스냅이라는 데까지 지지한다: C·H를 함께 격자점에서 빼면 분열이 σ는 1/14 이하, π는 1/170 이하로 준다(위 문단; 탄소 2개 대 4개의 몫만 따로 가르지는 않았다). 남는 몫(σ 0.70·0.66 mHa, π 0.02 mHa 안팎)은 핵을 정확히 두어도 남는 이산화(격자·상자) 몫이다(π는 상자를 바꾼 독립 검산도 같은 크기). π의 이유는 측정과 맞지 않는다: π 분열도 99% 넘게 스냅 몫이고, 같은 m의 σ 스냅 몫(15.5·10.2 mHa)의 1/4·1/2.3이다(몫은 섹터를 고정한 차: m = 2 쌍(e2g·e2u)은 스냅을 빼면 어느 섹터가 아래인지가 바뀌어 남는 몫이 스냅 몫과 반대 방향이다). π가 거의 타지 않는 것은 남는 이산화 몫이다(σ의 2.4·3.5%). h = R/30은 C 고리만 곧게 하고 π 쌍 분열을 줄이지 못한다(독립 검산 3.99·4.25 mHa; H는 반지름 차 0.64%(지금 0.52%), C–H 2.016 대 2.045(차 1.4%, 지금 0.2%)).
- π 쌍이 덜 갈라짐: 맞다. π 3.85·4.31 mHa는 σ 16.25·9.50 mHa의 1/4.2·1/2.2.
- π 밴드: 간격 62.0 : 119.6 : 63.6 mHa ≈ Hückel 1 : 2 : 1, 폭 245.2 mHa = 4|β|에서 |β| = 0.0613 Ha, 여섯 준위 평균 α = −14.2827 Ha.
- σ의 m = 3: Gemini는 b1u(원자 중심)를 예상했으나 계단 12는 섹터 (+,−,+)의 결합 중심 b2u다. 원자 중심 b1u 조합은 코어 밴드에 있다.

결정 대기(추천 순):
1. 부분격자 맥놀이 (m = 0)+(m = 3): π 1 + π 6(a2u + b2g)의 실수 중첩은 탄소 {C0, C2, C4}와 {C1, C3, C5} 사이를 주기 25.6 au로 오간다. 두 성분 모두 비축퇴라 쌍 분열과 무관하고, 캐시된 두 계단의 선형결합만 있으면 된다(새 관측량 불필요). σ판 7 + 12(a1g + b2u)는 두 결합 집합 사이를 9.76 au로 오간다.
2. 키랄 ψ±와 ⟨L_z⟩ 표시: 캐시된 쌍의 복소 결합과 L_z 관측량(FFT 미분)이 필요하다. 지금 기하에서는 정상상태가 아니라 ⟨L_z⟩가 위 주기로 +L₀과 −L₀ 사이를 오간다. 스냅을 빼면 주기가 σ 약 8900..9600 au, π 2.6·10⁵ au 이상으로 길어진다 → 3번 뒤가 정직하다.
3. 기하 정정(스냅 제거): 쌍 분열은 크게 줄고(위 측정), 대가는 코어 밴드가 16.3 mHa로 갈리는 것이다(격자점 어긋남 몫). 모든 계단의 +58.5..+90.1 mHa 상승은 코어에서는 대부분 고리가 제 크기로 돌아간 몫이다(위 문단; 나머지 계단은 가르지 않았다). 스냅을 뺀 실행의 에너지는 벤젠 아크의 에너지 창(`--selftest-benzene`: 코어 계단 1..3 최고 < −8 Ha·폭 < 1 Ha; `--selftest-benzene-ring`: 계단 7 > 계단 1 + 5 Ha·< −10 Ha, 계단 8 − 7 간격 0.05..1 Ha; `--selftest-benzene-pi`: π 1..3 −20..0 Ha)을 모두 지키지만, `--selftest-benzene-pi`의 오름차순 단언(π 1 ≤ π 2 ≤ π 3) 중 π 2 ≤ π 3은 그 실행에서 깨진다(π 2가 17 µHa 위; 쌍 안 순서는 위 [scenario] 고리 쌍 순서 항목의 섹터 선택이 정한다) → 스냅을 빼려면 쌍 안 순서를 코드가 보증해야 한다(쌍을 다 찾은 뒤 에너지순 재배열; 그러면 이 단언은 그대로 둔다).
4. 회전하는 덩어리 (m = +1)+(m = +2): π에서 e1g와 e2u의 키랄 성분 중첩은 52.5 au에 한 바퀴 돈다. 2번이 전제.
5. D6h 라벨(a1g, e1u, …): 격자의 정확한 대칭은 D2h뿐이라 섹터만으로는 a1g와 e2g의 한 멤버처럼 같은 섹터를 가르지 못한다. `ladder_label`이 내는 이름을 바꾸면 커밋된 단언(2902e19 `tests/state_ladder_test.cpp`의 `valence 1 (sigma)` 등)을 고치는 일이고, 이완 뒤 `orbital_name`에서 덧붙이기만 하면 커밋된 단언은 그대로다(커밋된 아크는 라벨을 읽지 않고 `benzene_director_test`는 이완 전 이름만 본다; 이번 `--selftest-benzene-pi`는 `pi N`과 정확히 비교하므로 함께 바꿔야 한다) → 사용자 결정.
6. B_z: 지금 기하에서는 비추천. 쌍 분열을 오비탈 Zeeman 분리 B·L₀이 넘으려면 π 쌍에 B ≳ 0.008 a.u.(약 1890..1950 T: e1g 3.846 mHa / 0.4634, e2u 4.307 mHa / 0.5346)가 들고(σ 쌍은 그 2.0..4.2배), 스냅 찌그러짐에서 온 분열을 장으로 덮는 셈이다. 스냅을 빼면 π 쌍의 문턱이 약 4..5·10⁻⁵ a.u.(9..11 T)로 내려가므로 3번 뒤에 다시 판단.

## 2026-12-07 4f8b4a3 외부 리뷰 후속 — 미해결 항목 (수정분은 git log 참조)

4f8b4a3에 대한 외부 리뷰(Gemini)를 코드와 대조하며 확인했지만 고치지 않은 항목과, `project_psi` 수정 중에 찾은 항목(끝의 여섯). CPU 사본을 읽는 psi 프로브가 readback 실패를 버리던 것(`BaseDirector::probe_psi`, `--selftest-probe-fault`),
`shell_soup`의 구마다 `reserve`, 그 후속 수정을 검수하다 찾은 `Engine::project_psi`의 실패 은닉과 그 정책(취소된 측정은 레이저·이완·흡수 집계를 그대로 두고, 건너뛴 감쇠 시행의 구간은 다음 시행이 덮되 새 상태나 재무장에서 버린다; `--selftest-project-fault`, vkcheck `fault_project_psi`·`project_psi_invalidate`)은 고쳤다.

- **[scenario/app]** 씬이 GPU 경로를 떠난 뒤에는 `ensure_cpu_current`가 readback 없이 true를 돌려주고(`!gpu_ok_`), `probe_psi`를 거치는 psi 프로브는 CPU 사본을 읽는다. 그 사본은 CPU에 마지막으로 둔 psi(프로브·측정의 readback, 시드, 올리지 못한 상태, 수소 `upload_field_tables`가 실패한 출구가 `leave_gpu_path()` 직전에 하는 readback(장치 psi가 진실일 때 필드·레이저 설정에서; 성공하면 장치가 스텝하던 상태 그대로다. `upload_potential_tables`의 같은 출구는 두 호출처가 먼저 새 `sim_`을 두고 `cpu_is_truth_ = true`로 하므로 readback하지 않는다); H2+는 보이던 아틀라스 오비탈이 있으면 그것을 부팅 축에서 다시 샘플링해 둔다)이고 그때부터 CPU가 스텝한다: 떠나기 직전 장치가 스텝하던 상태와 다를 수 있다. 벤젠 아크는 측정하는 상태가 화면에 있는지(`shown()`)를 같은 콜백에서 단언하고, GPU 경로를 떠나면 `free_state_buffers`가 그것을 −1로 되돌리므로 그 측정은 실패한다. CPU 사본 프로브로 물리를 재는 H2+·수소 아크(`h2p`, `rotor`, `efield`, `kepler`; `probe-fault`는 회복 판독에서 `gpu_ok()`를 본다)와 `probe_population`으로 재는 수소 아크(`rotate`, `magnetic`, `partial`; 이 프로브는 `gpu_ok_`를 보지 않고 `project_psi`로 장치 psi를 투영해, 이탈 뒤에는 더는 스텝되지 않는 장치 psi를 읽고, 장치를 잃었으면 투영이 실패해 NaN을 낸다(매니폴드가 준비되기 전에는 늘 0); `project-fault`는 프로브·레이저·감쇠 레그에서 `gpu_ok()`를 본다)는 `director().gpu_ok()`를 보지 않아, 아크 도중의 이탈은 각 아크의 물리 창으로 걸러진다(`rotor`의 킥 전 이탈은 `kick()`이 GPU 경로 밖에서 거절해 실패한다; 창마다 실패하는지는 확인하지 않았다) → 측정 시점마다 `gpu_ok()` 단언.
- **[scenario]** 성공한 프로브는 CPU 사본을 진실로 만든다(`ensure_cpu_current`의 `cpu_is_truth_ = true`). 그래서 다음 `run_frame`의 `bridge_cpu_state`가 256³ peak 스캔, psi 전체 업로드(256³에서 134 MB, 방금 읽어 온 것과 비트 단위로 같은 데이터), `display_due()`이면 표시 텍스처 쓰기를 다시 하고, 그 업로드가 실패하면 씬은 GPU 경로를 떠난다: 읽기만 하는 프로브가 실패 지점을 하나 만든다. 호출마다 `pending_gpu_steps_ = 0`이기도 해서, 아크 콜백(`sched_.poll`은 틱 공급과 `run_frame` 사이에 돈다)에서 부르면 그 프레임에 공급된 스텝(한 틱 분량)이 버려진다(시뮬레이션 시간에 아직 더하지 않은 공급이라 물리 손실은 없고 아크의 진행만 그만큼 늦다). 이 프로브들은 아크와 유닛 테스트에서만 불린다. 읽기 전용으로 바꾸려면 프로브마다 새 readback이 필요하다(`readback_buf_`는 `capture_psi`(착지, 그리고 Krylov Store의 기저 열마다)·정화·π 패리티 투영, 수소의 아틀라스 h-audit, `probe_readback`이 함께 쓰고, 정화와 패리티 투영 뒤에는 투영 전 psi가 남는다). 그러면 연이은 프로브를 readback 한 번으로 묶던 것이 사라진다(`--selftest-benzene-pi`의 섹터 판독 readback 3 → 9회) → 비용과 그 실패 지점 모두 이 프로브를 부르는 아크·유닛 테스트에서만 생기므로 보류; 바꾼다면 psi를 바꾸는 모든 장치 쓰기마다 올리는 세대 번호를 키로 한 readback 캐시와 함께(스텝 수만으로는 안 된다: `--selftest-benzene-pi`는 스텝 없이 `show_cached`의 `copy_into_psi`로 π 2·3을 넣고, 업로드·`combine_basis`·`superpose_into_psi`·`scale`도 스텝 없이 psi를 바꾼다).
- **[tests]** Surface 뷰에서 캐시된 계단으로 옮길 때(De-excite·패널 행 클릭) 메시가 새 psi로 바뀌는지를 보는 아크가 없다. 동작은 맞다: `show_cached`→`show_device_psi`→`write_display_texture`가 Surface에서 `mc_dirty_`를 세우고, `run_frame`은 일시정지 중에도 매 프레임 돌아 그다음 `run_frame`에서 다시 추출한다(D 키·아크 콜백은 `run_frame` 앞이라 같은 프레임, 패널의 De-excite 버튼·행 클릭은 `run_frame` 뒤라 다음 프레임; 2026-12-06 진단 실행: 일시정지·Surface에서 계단 8 → 7 De-excite 뒤 화면이 새로 추출한 계단 7과 디더 ±1 안에서 같았고, 행 클릭 두 번 모두 메시가 바뀌었다). `--selftest-benzene-ring`의 Surface 레그는 Tab을 한 번 누르고, 이어지는 Excite가 relax를 시작하며 Cloud로 되돌리므로 그 아크의 캐시 이동은 모두 Cloud에서 일어난다 → `--selftest-benzene-shell`처럼 프레임 판독(`grab_frame`·`changed_pixels`)으로 Surface에서 캐시 이동 전후 프레임이 바뀌는지 단언.
- **[scenario]** 감쇠와 레이저가 함께 켜진 타이틀 틱에서 시행이 점프하면(psi 재구성) 같은 틱의 레이저 판독(제목의 P(1s)·P(2pz), `laser_ground_population`·`laser_excited_population`)은 점프 전 deposit을 읽는다: 다음 타이틀 틱까지 이미 없는 상태를 보인다(Rabi 피크는 점프 전 실제 값과의 max라 그대로 맞다). 이 변경 전부터의 순서다 → 점프한 틱은 판독용으로 다시 deposit(실패하면 NaN)하거나 그 틱의 판독을 NaN으로.
- **[solver]** `project_psi`는 `vmaInvalidateAllocation`의 결과를 보지 않는다(엔진과 vkcheck의 다른 호출도 모두 같다). staging이 호스트 비일관(non-coherent) 메모리에 놓이고 invalidate가 메모리 부족으로 실패하면 이전 deposit의 캐시 라인을 읽고도 성공을 돌려줄 수 있다 → 모든 readback에서 결과를 검사할지 결단.
- **[scenario/physics]** 건너뛴 시행 뒤의 시행은 보류한 구간 전체를 자기 틱의 진폭으로 한 번에 추첨한다. 대체한 추첨들 사이에 무점프 감쇠(MCWF, 기본 켜짐)가 감쇠율이 섞인 중첩의 점유를 옮겼을 자리에서는 점프 확률이 O((γT)²) 높고(타이틀 구간 6.4 au(×16, 틱마다 제 프레임)의 (2s + 2pz)/√2: 보류 0.551, 정규 두 번 0.477, 정확한 MCWF 0.399; 선행 오차는 정규 주기의 두 배), 구동·정적 장·흡수체가 점유를 옮겼을 자리에서는 어느 쪽으로든 다르다. 그런 것 없는 고유상태 하나와 트랩(무점프 감쇠 없음)에서는 같다 → 정확한 무점프 생존 Σ|c_n|²e^{−Γ_n t}에서 대기 시간을 뽑으면 보류와 정규 주기의 편향이 함께 사라진다.
- **[scenario/physics]** 새 상태가 들어서도 마지막 시행(또는 건너뛴 틱) 뒤에 쌓인 부분 구간은 버리지 않고 새 psi의 다음 시행이 덮는다(이 변경 전부터; 이 변경은 보류한 구간만 버린다). 이완 배치는 감쇠 시간을 쌓지도 시행하지도 않으므로 이완 전에 쌓인 부분 구간도 이완된 psi로 넘어간다. 거꾸로 감쇠를 끄면 대기 구간은 더 쌓이지 않고, 다시 켤 때 남은 대기 구간이 시행 없이 버려진다: 끄기 전 감쇠가 켜진 채 쌓인 부분 구간의 위험이 사라진다(이 변경 전부터; 이 변경은 버린 양을 기록할 뿐이다) → 새 상태에서 대기 구간 전체를 버릴지, 측정이면 그 측정의 deposit으로 이 구간의 시행을 먼저 치를지(그 구간의 위험은 측정 전 상태의 것), 감쇠를 끌 때 그 구간을 먼저 시행할지 결단.
- **[app]** 건너뛴 감쇠 시행은 stderr 한 줄과 `projection_audit()` 카운터에만 남고 제목에는 표시가 없다(취소된 측정은 제목에 `cancelled (projection failed)`) → 연속 건너뜀을 제목에 보일지 결단.
- **[scenario/physics]** 이완 중에 E나 B를 0 아닌 값으로 바꾸거나(슬라이더의 한 번 변경 포함) 레이저를 켜 B가 꺼지면 `upload_field_tables`는 실시간이 아니어서 이완 테이블을 그대로 두고, 이어지는 `leave_relax()`도 버리지 않는다. 옛 퍼텐셜의 테이블이 실시간에 남아, 그 뒤의 붕괴 플러시(감쇠 점프, n ≥ 0인 키 E)와 키 2·3·4 이완이 `ensure_relax_tables()`로 그것을 다시 쓴다(실시간의 장 변경, 실시간에 D로 감쇠 끄기, 키 1, R, 이완의 고원 완료가 버리거나 씬이 GPU 경로를 떠날 때까지; 감쇠가 꺼져 있으면 플러시는 한 번 쓰고 버린다). 이완 중에 E·B를 0으로 돌리거나 켜진 장의 축을 바꾸면 이완은 끝나지 않고 옛 장의 테이블로 계속 식는다. 이 변경 전부터의 순서다(a6be32c도 업로드 뒤 실시간 전환) → 그 장 업로드 전에 이완을 끝내거나(0 아닌 E·B 설정, 레이저의 B 끄기), 이완 중의 `upload_field_tables`가 새 퍼텐셜로 테이블을 다시 짓도록(0으로 돌리기·축 변경까지 덮는다).
