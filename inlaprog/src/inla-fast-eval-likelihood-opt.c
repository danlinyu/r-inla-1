// this is the optimized version of the inla-fast-eval-likelihood.c

static inline void fe_atomic_store_ptr(double **target, double *val)
{
	__atomic_store_n(target, val, __ATOMIC_RELEASE);
}

static inline double *fe_atomic_load_ptr(double *const *target)
{
	return __atomic_load_n(target, __ATOMIC_ACQUIRE);
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((target_clones(INLA_CLONE_TARGETS "default")))
void loglikelihood_fast_eval_stdgaussian_identity_link(int POSSIBLY_UNUSED(thread_id), int nt, void *arg,
						       double *RESTRICT_UNUSED(x), double *RESTRICT acoof, double *RESTRICT bcoof,
						       double *RESTRICT ccoof)
{
	Data_section_tp *ds = (Data_section_tp *) arg;
	inla_fast_eval_tp *e = ds->fast_eval;
	int n = e->d_idx->n;

	double *store0_ptr = fe_atomic_load_ptr(&e->store0);
	if (!store0_ptr) {
#pragma omp critical (Name_2bae132659e97e9352c315c08ae915f04249a991)
		{
			store0_ptr = fe_atomic_load_ptr(&e->store0);
			if (!store0_ptr) {
				double *mem = Calloc(3 * n, double);
				double *pre_a = mem;
				double *pre_b = mem + n;
				double *pre_c = mem + 2 * n;

				const double *RESTRICT y = e->y;
				const double *RESTRICT offset = e->offset;
				const bool w1 = e->w1;
				const bool d1 = e->d1;

				if (likely(w1 && d1)) {
#pragma omp simd
					for (int i = 0; i < n; i++) {
						double yi = y[i] - offset[i];
						pre_a[i] = fma(-0.5, yi * yi, LOG_NORMC_GAUSSIAN);
						pre_b[i] = yi;
						pre_c[i] = 1.0;
					}
				} else if (w1 && !d1) {
					const double *RESTRICT d = e->d_idx->val;
#pragma omp simd
					for (int i = 0; i < n; i++) {
						double yi = y[i] - offset[i];
						double di = d[i];
						pre_a[i] = di * fma(-0.5, yi * yi, LOG_NORMC_GAUSSIAN);
						pre_b[i] = di * yi;
						pre_c[i] = di;
					}
				} else if (!w1 && d1) {
					double *logw = Calloc(n, double);
					GMRFLib_log(n, e->w, logw);
					const double *RESTRICT w = e->w;
#pragma omp simd
					for (int i = 0; i < n; i++) {
						double yi = y[i] - offset[i];
						double tau = w[i];
						pre_a[i] = fma(-0.5 * tau, yi * yi, LOG_NORMC_GAUSSIAN + 0.5 * logw[i]);
						pre_b[i] = tau * yi;
						pre_c[i] = tau;
					}
					Free(logw);
				} else {
					double *logw = Calloc(n, double);
					GMRFLib_log(n, e->w, logw);
					const double *RESTRICT w = e->w;
					const double *RESTRICT d = e->d_idx->val;
#pragma omp simd
					for (int i = 0; i < n; i++) {
						double yi = y[i] - offset[i];
						double tau = w[i];
						double di = d[i];
						double d_tau = di * tau;
						double a_val = fma(-0.5 * tau, yi * yi, LOG_NORMC_GAUSSIAN + 0.5 * logw[i]);
						pre_a[i] = di * a_val;
						pre_b[i] = d_tau * yi;
						pre_c[i] = d_tau;
					}
					Free(logw);
				}
				fe_atomic_store_ptr(&e->store0, mem);
				store0_ptr = mem;
			}
		}
	}

	const double *RESTRICT pre_a = store0_ptr;
	const double *RESTRICT pre_b = store0_ptr + n;
	const double *RESTRICT pre_c = store0_ptr + 2 * n;

	if (likely(e->seq)) {
		int j0 = e->d_idx->idx[0];
		Memcpy(acoof + j0, pre_a, n * sizeof(double));
		Memcpy(bcoof + j0, pre_b, n * sizeof(double));
		Memcpy(ccoof + j0, pre_c, n * sizeof(double));
	} else {
		const int *RESTRICT idx = e->d_idx->idx;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
		for (int i = 0; i < n; i++) {
			int j = idx[i];
			acoof[j] = pre_a[i];
			bcoof[j] = pre_b[i];
			ccoof[j] = pre_c[i];
		}
	}
}

#pragma GCC diagnostic pop

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((target_clones(INLA_CLONE_TARGETS "default")))
void loglikelihood_fast_eval_gaussian_identity_link(int thread_id, int nt, void *arg,
						    double *RESTRICT_UNUSED(x), double *RESTRICT acoof, double *RESTRICT bcoof,
						    double *RESTRICT ccoof)
{
	Data_section_tp *ds = (Data_section_tp *) arg;
	inla_fast_eval_tp *e = ds->fast_eval;
	double log_prec_limit = -log(INLA_REAL_SMALL);
	int n = e->d_idx->n;
	double lprec, prec;

	double *store0_ptr = fe_atomic_load_ptr(&e->store0);
	if (!store0_ptr) {
#pragma omp critical (Name_f29d11438ebc09b2d2fcbd1b59de7b0f1638b365)
		{
			store0_ptr = fe_atomic_load_ptr(&e->store0);
			if (!store0_ptr) {
				double *mem = Calloc(3 * n, double);
				double *logw = mem;
				double *y_pre = mem + n;
				double *half_y2 = mem + 2 * n;
				if (!e->w1) {
					GMRFLib_log(n, e->w, logw);
				}
#pragma omp simd
				for (int i = 0; i < n; i++) {
					double yi = e->y[i] - e->offset[i];
					y_pre[i] = yi;
					half_y2[i] = 0.5 * yi * yi;
				}
				fe_atomic_store_ptr(&e->store0, mem);
				store0_ptr = mem;
			}
		}
	}

	if (likely(ds->data_observations.log_prec_gaussian_offset[thread_id][0] > log_prec_limit)) {
		lprec = ds->data_observations.log_prec_gaussian[thread_id][0];
		prec = exp(lprec);
	} else {
		double prec_offset = map_precision_forward(ds->data_observations.log_prec_gaussian_offset[thread_id][0], MAP_FORWARD, NULL);
		double prec_var = map_precision_forward(ds->data_observations.log_prec_gaussian[thread_id][0], MAP_FORWARD, NULL);
		prec = 1.0 / (1.0 / prec_offset + 1.0 / prec_var);
		lprec = log(prec);
	}

	const double *RESTRICT logw = store0_ptr;
	const double *RESTRICT y = store0_ptr + n;
	const double *RESTRICT half_y2 = store0_ptr + 2 * n;
	const bool w1 = e->w1;
	const bool d1 = e->d1;
	const double b_base = LOG_NORMC_GAUSSIAN + 0.5 * lprec;

	if (likely(e->seq)) {
		int j0 = e->d_idx->idx[0];
		double *RESTRICT a0 = acoof + j0;
		double *RESTRICT b0 = bcoof + j0;
		double *RESTRICT c0 = ccoof + j0;

		if (likely(w1 && d1)) {
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				a0[i] = fma(-prec, half_y2[i], b_base);
				b0[i] = prec * y[i];
				c0[i] = prec;
			}
		} else if (w1 && !d1) {
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				double di = d[i];
				double d_prec = di * prec;
				a0[i] = di * fma(-prec, half_y2[i], b_base);
				b0[i] = d_prec * y[i];
				c0[i] = d_prec;
			}
		} else if (!w1 && d1) {
			const double *RESTRICT w = e->w;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				double tau = prec * w[i];
				a0[i] = fma(-tau, half_y2[i], b_base + 0.5 * logw[i]);
				b0[i] = tau * y[i];
				c0[i] = tau;
			}
		} else {
			const double *RESTRICT w = e->w;
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				double tau = prec * w[i];
				double di = d[i];
				double d_tau = di * tau;
				double a_val = fma(-tau, half_y2[i], b_base + 0.5 * logw[i]);
				a0[i] = di * a_val;
				b0[i] = d_tau * y[i];
				c0[i] = d_tau;
			}
		}
	} else {
		const int *RESTRICT idx = e->d_idx->idx;

		if (likely(w1 && d1)) {
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				int j = idx[i];
				acoof[j] = fma(-prec, half_y2[i], b_base);
				bcoof[j] = prec * y[i];
				ccoof[j] = prec;
			}
		} else if (w1 && !d1) {
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				int j = idx[i];
				double di = d[i];
				double d_prec = di * prec;
				acoof[j] = di * fma(-prec, half_y2[i], b_base);
				bcoof[j] = d_prec * y[i];
				ccoof[j] = d_prec;
			}
		} else if (!w1 && d1) {
			const double *RESTRICT w = e->w;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				int j = idx[i];
				double tau = prec * w[i];
				acoof[j] = fma(-tau, half_y2[i], b_base + 0.5 * logw[i]);
				bcoof[j] = tau * y[i];
				ccoof[j] = tau;
			}
		} else {
			const double *RESTRICT w = e->w;
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for simd num_threads(nt) schedule(simd: static, FE_CHUNK_SIZE) if(parallel: n > FE_OMP_LIMIT && nt > 1)
			for (int i = 0; i < n; i++) {
				int j = idx[i];
				double tau = prec * w[i];
				double di = d[i];
				double d_tau = di * tau;
				double a_val = fma(-tau, half_y2[i], b_base + 0.5 * logw[i]);
				acoof[j] = di * a_val;
				bcoof[j] = d_tau * y[i];
				ccoof[j] = d_tau;
			}
		}
	}
}

#pragma GCC diagnostic pop

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((target_clones(INLA_CLONE_TARGETS "default")))
void loglikelihood_fast_eval_poisson_log_link(int POSSIBLY_UNUSED(thread_id), int nt, void *arg,
					      double *RESTRICT x, double *RESTRICT acoof, double *RESTRICT bcoof, double *RESTRICT ccoof)
{
	Data_section_tp *ds = (Data_section_tp *) arg;
	inla_fast_eval_tp *e = ds->fast_eval;
	int n = e->d_idx->n;

	double *store0_ptr = fe_atomic_load_ptr(&e->store0);
	if (!store0_ptr) {
#pragma omp critical (Name_aaab16d4d530d920a8e4b175a86ae6fdb937969f)
		{
			store0_ptr = fe_atomic_load_ptr(&e->store0);
			if (!store0_ptr) {
				double *tmp = Calloc(n, double);
				double *tmpp = Calloc(n, double);
				bool *zeroE_tmp = Calloc(n, bool);
				bool has_zeroE = false;
				GMRFLib_log(n, e->E, tmp);
				for (int i = 0; i < n; i++) {
					if (ISZERO(e->E[i])) {
						zeroE_tmp[i] = 1;
						tmp[i] = 0.0;  /* set log(E[i])=0 */
						has_zeroE = true;
					}
					double lfact = my_gsl_sf_lnfact((int) e->y[i]);
					double logE_off = tmp[i] + e->offset[i];
					tmp[i] = logE_off;
					/*
					 * Precompute y * (logE + offset) - log(y!) so hot loop avoids log_yfact load 
					 */
					tmpp[i] = e->y[i] * logE_off - lfact;
				}
				if (has_zeroE) {
					e->zeroE = zeroE_tmp;
				} else {
					Free(zeroE_tmp);
					e->zeroE = NULL;
				}
				e->store1 = tmpp;	       /* y * (logE + offset) - log(y!) */
				fe_atomic_store_ptr(&e->store0, tmp);	/* logE + offset */
				store0_ptr = tmp;
			}
		}
	}

	const double *RESTRICT logE = store0_ptr;
	const double *RESTRICT pre_const = e->store1;
	const double *RESTRICT y = e->y;
	const bool *RESTRICT zeroE = e->zeroE;

	if (likely(e->seq)) {
		int j0 = e->d_idx->idx[0];
		const double *RESTRICT x_j0 = x + j0;
		double *RESTRICT acoof_j0 = acoof + j0;
		double *RESTRICT bcoof_j0 = bcoof + j0;
		double *RESTRICT ccoof_j0 = ccoof + j0;

		if (likely(e->d1)) {
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x_j0[i0 + k] + logE[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				if (unlikely(zeroE != NULL)) {
					inla_zero_if_true(len, exx, zeroE + i0);
				}
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					double ex = exx[k];
					double x0 = x_j0[idx_i];
					double poly = 1.0 + x0 * (0.5 * x0 - 1.0);
					acoof_j0[idx_i] = pre_const[idx_i] - ex * poly;
					bcoof_j0[idx_i] = y[idx_i] + ex * (x0 - 1.0);
					ccoof_j0[idx_i] = ex;
				}
			}
		} else {
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x_j0[i0 + k] + logE[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				if (unlikely(zeroE != NULL)) {
					inla_zero_if_true(len, exx, zeroE + i0);
				}
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					double ex = exx[k];
					double x0 = x_j0[idx_i];
					double di = d[idx_i];
					double poly = 1.0 + x0 * (0.5 * x0 - 1.0);
					acoof_j0[idx_i] = di * (pre_const[idx_i] - ex * poly);
					bcoof_j0[idx_i] = di * (y[idx_i] + ex * (x0 - 1.0));
					ccoof_j0[idx_i] = di * ex;
				}
			}
		}
	} else {
		const int *RESTRICT idx = e->d_idx->idx;

		if (likely(e->d1)) {
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x[idx[i0 + k]] + logE[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				if (unlikely(zeroE != NULL)) {
					inla_zero_if_true(len, exx, zeroE + i0);
				}
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					int j = idx[idx_i];
					double ex = exx[k];
					double x0 = x[j];
					double poly = 1.0 + x0 * (0.5 * x0 - 1.0);
					acoof[j] = pre_const[idx_i] - ex * poly;
					bcoof[j] = y[idx_i] + ex * (x0 - 1.0);
					ccoof[j] = ex;
				}
			}
		} else {
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x[idx[i0 + k]] + logE[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				if (unlikely(zeroE != NULL)) {
					inla_zero_if_true(len, exx, zeroE + i0);
				}
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					int j = idx[idx_i];
					double ex = exx[k];
					double x0 = x[j];
					double di = d[idx_i];
					double poly = 1.0 + x0 * (0.5 * x0 - 1.0);
					acoof[j] = di * (pre_const[idx_i] - ex * poly);
					bcoof[j] = di * (y[idx_i] + ex * (x0 - 1.0));
					ccoof[j] = di * ex;
				}
			}
		}
	}
}

#pragma GCC diagnostic pop

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((target_clones(INLA_CLONE_TARGETS "default")))
void loglikelihood_fast_eval_binomial_logit_link(int POSSIBLY_UNUSED(thread_id), int nt, void *arg,
						 double *RESTRICT x, double *RESTRICT acoof, double *RESTRICT bcoof, double *RESTRICT ccoof)
{
	Data_section_tp *ds = (Data_section_tp *) arg;
	inla_fast_eval_tp *e = ds->fast_eval;
	int n = e->d_idx->n;

	double *store0_ptr = fe_atomic_load_ptr(&e->store0);
	if (!store0_ptr) {
#pragma omp critical (Name_d524d7d00cff3e0d3400009dc9b3187c4b84fa49)
		{
			store0_ptr = fe_atomic_load_ptr(&e->store0);
			if (!store0_ptr) {
				double *tmp = Calloc(n, double);
				double *tmpp = Calloc(n, double);
				for (int i = 0; i < n; i++) {
					gsl_sf_result res = { 0, 0 };
					gsl_sf_lnchoose_e((unsigned int) e->nb[i], (unsigned int) e->y[i], &res);
					/*
					 * Precompute log(n choose y) + y * offset[i] 
					 */
					tmp[i] = res.val + e->y[i] * e->offset[i];
					tmpp[i] = e->nb[i] - e->y[i];
				}
				e->store1 = tmpp;	       /* nb - y */
				fe_atomic_store_ptr(&e->store0, tmp);	/* log(n choose y) + y * offset */
				store0_ptr = tmp;
			}
		}
	}

	const double *RESTRICT offset = e->offset;
	const double *RESTRICT pre_const = store0_ptr;
	const double *RESTRICT nb_minus_y = e->store1;
	const double *RESTRICT y = e->y;
	const double *RESTRICT nb = e->nb;

	if (likely(e->seq)) {
		int j0 = e->d_idx->idx[0];
		const double *RESTRICT x_seq = x + j0;
		double *RESTRICT acoof_seq = acoof + j0;
		double *RESTRICT bcoof_seq = bcoof + j0;
		double *RESTRICT ccoof_seq = ccoof + j0;

		if (likely(e->d1)) {
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double l1p[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x_seq[i0 + k] + offset[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				GMRFLib_log1p(len, exx, l1p);
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					double ex = exx[k];
					double a = 1.0 / (1.0 + ex);
					double x0 = x_seq[idx_i];
					double ac = pre_const[idx_i] + y[idx_i] * x0 - nb[idx_i] * l1p[k];
					double bc = (y[idx_i] - nb_minus_y[idx_i] * ex) * a;
					double cc = -nb[idx_i] * ex * (a * a);
					acoof_seq[idx_i] = ac + x0 * (-bc + 0.5 * x0 * cc);
					bcoof_seq[idx_i] = bc - x0 * cc;
					ccoof_seq[idx_i] = -cc;
				}
			}
		} else {
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double l1p[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x_seq[i0 + k] + offset[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				GMRFLib_log1p(len, exx, l1p);
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					double ex = exx[k];
					double a = 1.0 / (1.0 + ex);
					double x0 = x_seq[idx_i];
					double di = d[idx_i];
					double d_a = di * a;
					double ac = pre_const[idx_i] + y[idx_i] * x0 - nb[idx_i] * l1p[k];
					double d_bc = (y[idx_i] - nb_minus_y[idx_i] * ex) * d_a;
					double d_cc = -nb[idx_i] * ex * (d_a * a);
					acoof_seq[idx_i] = di * ac + x0 * (-d_bc + 0.5 * x0 * d_cc);
					bcoof_seq[idx_i] = d_bc - x0 * d_cc;
					ccoof_seq[idx_i] = -d_cc;
				}
			}
		}
	} else {
		const int *RESTRICT idx = e->d_idx->idx;

		if (likely(e->d1)) {
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double l1p[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x[idx[i0 + k]] + offset[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				GMRFLib_log1p(len, exx, l1p);
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					int j = idx[idx_i];
					double ex = exx[k];
					double a = 1.0 / (1.0 + ex);
					double x0 = x[j];
					double ac = pre_const[idx_i] + y[idx_i] * x0 - nb[idx_i] * l1p[k];
					double bc = (y[idx_i] - nb_minus_y[idx_i] * ex) * a;
					double cc = -nb[idx_i] * ex * (a * a);
					acoof[j] = ac + x0 * (-bc + 0.5 * x0 * cc);
					bcoof[j] = bc - x0 * cc;
					ccoof[j] = -cc;
				}
			}
		} else {
			const double *RESTRICT d = e->d_idx->val;
#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
			for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
				double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double exx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				double l1p[FE_BLOCK_SIZE] __attribute__((aligned(64)));
				int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xx[k] = x[idx[i0 + k]] + offset[i0 + k];
				}
				GMRFLib_exp(len, xx, exx);
				GMRFLib_log1p(len, exx, l1p);
#pragma omp simd
				for (int k = 0; k < len; k++) {
					int idx_i = i0 + k;
					int j = idx[idx_i];
					double ex = exx[k];
					double a = 1.0 / (1.0 + ex);
					double x0 = x[j];
					double di = d[idx_i];
					double d_a = di * a;
					double ac = pre_const[idx_i] + y[idx_i] * x0 - nb[idx_i] * l1p[k];
					double d_bc = (y[idx_i] - nb_minus_y[idx_i] * ex) * d_a;
					double d_cc = -nb[idx_i] * ex * (d_a * a);
					acoof[j] = di * ac + x0 * (-d_bc + 0.5 * x0 * d_cc);
					bcoof[j] = d_bc - x0 * d_cc;
					ccoof[j] = -d_cc;
				}
			}
		}
	}
}

#pragma GCC diagnostic pop

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((target_clones(INLA_CLONE_TARGETS "default")))
void loglikelihood_fast_eval_nbinomial_log_link(int thread_id, int nt, void *arg,
						double *RESTRICT x, double *RESTRICT acoof, double *RESTRICT bcoof, double *RESTRICT ccoof)
{
	Data_section_tp *ds = (Data_section_tp *) arg;
	inla_fast_eval_tp *e = ds->fast_eval;
	int n = e->d_idx->n;

	const double *RESTRICT y = e->y;
	const double *RESTRICT E = e->E;
	const double *RESTRICT S = e->S;

	double *store0_ptr = fe_atomic_load_ptr(&e->store0);
	if (!store0_ptr) {
#pragma omp critical (Name_4a6ff8f1e880df0284478deb75aefa66c60debcb)
		{
			store0_ptr = fe_atomic_load_ptr(&e->store0);
			if (!store0_ptr) {
				double *tmp = Calloc(n, double);
				double *tmpp = Calloc(n, double);
				GMRFLib_log(n, (double *) E, tmp);
#pragma omp simd
				for (int i = 0; i < n; i++) {
					tmp[i] += e->offset[i];
				}
				for (int i = 0; i < n; i++) {
					tmpp[i] = my_gsl_sf_lnfact((int) y[i]);
				}
				e->store1 = tmpp;	       /* log(y!) */
				fe_atomic_store_ptr(&e->store0, tmp);	/* log(E) + offset */
				store0_ptr = tmp;
			}
		}
	}

	const double *RESTRICT logE = store0_ptr;
	const double *RESTRICT log_yfact = e->store1;
	const double log_theta = ds->data_observations.log_size[thread_id][0];
	const double exp_theta = exp(log_theta);
	const int variant = ds->variant;
	Assert(variant >= 0 && variant <= 2);

	const double lgam_exp_theta = likely(variant == 0) ? lgamma(exp_theta) : 0.0;
	const double n_log_theta = likely(variant == 0) ? (exp_theta * log_theta) : 0.0;

	if (likely(e->seq)) {
		int j0 = e->d_idx->idx[0];
		double *RESTRICT acoof_j0 = acoof + j0;
		double *RESTRICT bcoof_j0 = bcoof + j0;
		double *RESTRICT ccoof_j0 = ccoof + j0;
		const double *RESTRICT x_j0 = x + j0;
		const double *RESTRICT d = e->d_idx->val;
		const int is_d1 = e->d1;

#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
		for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
			double nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double log_nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double xarg0[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double lgam0[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double lgam1[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double mu[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double mu_plus_nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double log_mu_plus_nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;

			if (likely(variant == 0)) {
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xarg0[k] = y[i0 + k] + exp_theta;
					xx[k] = x_j0[i0 + k] + logE[i0 + k];
				}
				LGAMMAfn_m(len, xarg0, lgam0);
				GMRFLib_exp(len, xx, mu);
#pragma omp simd
				for (int k = 0; k < len; k++) {
					mu_plus_nn[k] = mu[k] + exp_theta;
				}
				GMRFLib_log(len, mu_plus_nn, log_mu_plus_nn);

				if (likely(is_d1)) {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						double y_k = y[idx_i];
						double n_plus_y = exp_theta + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = exp_theta * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x_j0[idx_i];

						double ac = (lgam0[k] - lgam_exp_theta) - log_yfact[idx_i] +
						    n_log_theta + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -exp_theta * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof_j0[idx_i] = ac + x0 * (-bc + 0.5 * x0 * cc);
						bcoof_j0[idx_i] = bc - x0 * cc;
						ccoof_j0[idx_i] = -cc;
					}
				} else {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						double y_k = y[idx_i];
						double n_plus_y = exp_theta + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = exp_theta * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x_j0[idx_i];
						double di = d[idx_i];

						double ac = (lgam0[k] - lgam_exp_theta) - log_yfact[idx_i] +
						    n_log_theta + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -exp_theta * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof_j0[idx_i] = di * (ac + x0 * (-bc + 0.5 * x0 * cc));
						bcoof_j0[idx_i] = di * (bc - x0 * cc);
						ccoof_j0[idx_i] = -di * cc;
					}
				}
			} else {
				if (variant == 1) {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						nn[k] = E[i0 + k] * exp_theta;
					}
				} else {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						nn[k] = S[i0 + k] * exp_theta;
					}
				}
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xarg0[k] = y[i0 + k] + nn[k];
					xx[k] = x_j0[i0 + k] + logE[i0 + k];
				}
				LGAMMAfn_m(len, xarg0, lgam0);
				LGAMMAfn_m(len, nn, lgam1);
				GMRFLib_log(len, nn, log_nn);
				GMRFLib_exp(len, xx, mu);

#pragma omp simd
				for (int k = 0; k < len; k++) {
					mu_plus_nn[k] = mu[k] + nn[k];
				}
				GMRFLib_log(len, mu_plus_nn, log_mu_plus_nn);

				if (likely(is_d1)) {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						double n_k = nn[k];
						double y_k = y[idx_i];
						double n_plus_y = n_k + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = n_k * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x_j0[idx_i];

						double ac = (lgam0[k] - lgam1[k]) - log_yfact[idx_i] +
						    n_k * log_nn[k] + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -n_k * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof_j0[idx_i] = ac + x0 * (-bc + 0.5 * x0 * cc);
						bcoof_j0[idx_i] = bc - x0 * cc;
						ccoof_j0[idx_i] = -cc;
					}
				} else {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						double n_k = nn[k];
						double y_k = y[idx_i];
						double n_plus_y = n_k + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = n_k * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x_j0[idx_i];
						double di = d[idx_i];

						double ac = (lgam0[k] - lgam1[k]) - log_yfact[idx_i] +
						    n_k * log_nn[k] + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -n_k * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof_j0[idx_i] = di * (ac + x0 * (-bc + 0.5 * x0 * cc));
						bcoof_j0[idx_i] = di * (bc - x0 * cc);
						ccoof_j0[idx_i] = -di * cc;
					}
				}
			}
		}
	} else {
		const int *RESTRICT idx = e->d_idx->idx;
		const double *RESTRICT d = e->d_idx->val;
		const int is_d1 = e->d1;

#pragma omp parallel for num_threads(nt) schedule(static, FE_CHUNK_SIZE) if(n > FE_OMP_LIMIT && nt > 1)
		for (int i0 = 0; i0 < n; i0 += FE_BLOCK_SIZE) {
			double nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double log_nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double xarg0[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double lgam0[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double lgam1[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double xx[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double mu[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double mu_plus_nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			double log_mu_plus_nn[FE_BLOCK_SIZE] __attribute__((aligned(64)));
			int len = (n - i0 < FE_BLOCK_SIZE) ? (n - i0) : FE_BLOCK_SIZE;

			if (likely(variant == 0)) {
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xarg0[k] = y[i0 + k] + exp_theta;
					xx[k] = x[idx[i0 + k]] + logE[i0 + k];
				}
				LGAMMAfn_m(len, xarg0, lgam0);
				GMRFLib_exp(len, xx, mu);
#pragma omp simd
				for (int k = 0; k < len; k++) {
					mu_plus_nn[k] = mu[k] + exp_theta;
				}
				GMRFLib_log(len, mu_plus_nn, log_mu_plus_nn);

				if (likely(is_d1)) {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						int j = idx[idx_i];
						double y_k = y[idx_i];
						double n_plus_y = exp_theta + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = exp_theta * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x[j];

						double ac = (lgam0[k] - lgam_exp_theta) - log_yfact[idx_i] +
						    n_log_theta + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -exp_theta * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof[j] = ac + x0 * (-bc + 0.5 * x0 * cc);
						bcoof[j] = bc - x0 * cc;
						ccoof[j] = -cc;
					}
				} else {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						int j = idx[idx_i];
						double y_k = y[idx_i];
						double n_plus_y = exp_theta + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = exp_theta * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x[j];
						double di = d[idx_i];

						double ac = (lgam0[k] - lgam_exp_theta) - log_yfact[idx_i] +
						    n_log_theta + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -exp_theta * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof[j] = di * (ac + x0 * (-bc + 0.5 * x0 * cc));
						bcoof[j] = di * (bc - x0 * cc);
						ccoof[j] = -di * cc;
					}
				}
			} else {
				if (variant == 1) {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						nn[k] = E[i0 + k] * exp_theta;
					}
				} else {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						nn[k] = S[i0 + k] * exp_theta;
					}
				}
#pragma omp simd
				for (int k = 0; k < len; k++) {
					xarg0[k] = y[i0 + k] + nn[k];
					xx[k] = x[idx[i0 + k]] + logE[i0 + k];
				}
				LGAMMAfn_m(len, xarg0, lgam0);
				LGAMMAfn_m(len, nn, lgam1);
				GMRFLib_log(len, nn, log_nn);
				GMRFLib_exp(len, xx, mu);

#pragma omp simd
				for (int k = 0; k < len; k++) {
					mu_plus_nn[k] = mu[k] + nn[k];
				}
				GMRFLib_log(len, mu_plus_nn, log_mu_plus_nn);

				if (likely(is_d1)) {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						int j = idx[idx_i];
						double n_k = nn[k];
						double y_k = y[idx_i];
						double n_plus_y = n_k + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = n_k * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x[j];

						double ac = (lgam0[k] - lgam1[k]) - log_yfact[idx_i] +
						    n_k * log_nn[k] + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -n_k * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof[j] = ac + x0 * (-bc + 0.5 * x0 * cc);
						bcoof[j] = bc - x0 * cc;
						ccoof[j] = -cc;
					}
				} else {
#pragma omp simd
					for (int k = 0; k < len; k++) {
						int idx_i = i0 + k;
						int j = idx[idx_i];
						double n_k = nn[k];
						double y_k = y[idx_i];
						double n_plus_y = n_k + y_k;
						double inv_sum = 1.0 / mu_plus_nn[k];
						double p_k = n_k * inv_sum;
						double op_k = mu[k] * inv_sum;
						double x0 = x[j];
						double di = d[idx_i];

						double ac = (lgam0[k] - lgam1[k]) - log_yfact[idx_i] +
						    n_k * log_nn[k] + y_k * xx[k] - n_plus_y * log_mu_plus_nn[k];
						double bc = -n_k * op_k + y_k * p_k;
						double cc = -n_plus_y * p_k * op_k;

						acoof[j] = di * (ac + x0 * (-bc + 0.5 * x0 * cc));
						bcoof[j] = di * (bc - x0 * cc);
						ccoof[j] = -di * cc;
					}
				}
			}
		}
	}
}

#pragma GCC diagnostic pop
