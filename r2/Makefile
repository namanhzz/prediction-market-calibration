.PHONY: reproduce verify-inputs kalshi bayesian bayesian-decomp cross-platform robustness revision-diagnostics clustered followup diagnostic-tables figures test clean lint format

reproduce:
	$(MAKE) verify-inputs
	$(MAKE) kalshi
	$(MAKE) revision-diagnostics
	$(MAKE) bayesian-decomp
	$(MAKE) cross-platform
	$(MAKE) robustness
	$(MAKE) clustered
	$(MAKE) followup
	$(MAKE) diagnostic-tables
	$(MAKE) figures

verify-inputs:
	python scripts/verify_kalshi_inputs.py

kalshi:
	python scripts/run_kalshi.py

# Section 6 measurement-error decomposition (uses the event-clustered cell
# SEs produced by revision-diagnostics).
bayesian-decomp:
	XLA_FLAGS='--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_bayesian_decomp.py --warmup 3000 --draws 4000 --chains 4 --seed 42 --target-accept 0.999

# Supplementary trade-level category random-effects models (M0/M1/M2).
bayesian:
	python scripts/run_bayesian.py

cross-platform:
	python scripts/run_cross_platform.py

robustness:
	python scripts/run_robustness.py

revision-diagnostics:
	python scripts/run_revision_diagnostics.py

clustered:
	python scripts/compare_politics_size_clusters.py --draws 5000 --seed 2718

followup:
	python scripts/review_followup_checks.py --raw --bursts --size-bins

diagnostic-tables:
	python scripts/rebuild_kalshi_diagnostics.py
	python scripts/rebuild_politics_subgroups.py

figures:
	python scripts/rebuild_r2_displays.py

test:
	python -m pytest tests/ -v

lint:
	ruff check src/ scripts/ tests/

format:
	ruff format src/ scripts/ tests/

clean:
	rm -rf output/
