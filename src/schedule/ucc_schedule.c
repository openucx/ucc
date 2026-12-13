/**
 * Copyright (c) 2021-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */
#include "ucc_schedule.h"
#include "utils/ucc_compiler_def.h"
#include "utils/ucc_mpool.h"
#include "components/base/ucc_base_iface.h"
#include "coll_score/ucc_coll_score.h"
#include "core/ucc_context.h"
#ifdef ENABLE_GTEST
#include <stdatomic.h>
#endif

static void ucc_coll_task_mpool_obj_init(ucc_mpool_t *mp, void *obj, //NOLINT
                                         void *chunk) //NOLINT
{
    ucc_coll_task_t *task = obj;

    ucc_coll_task_construct(task);
}

static void ucc_coll_task_mpool_obj_cleanup(ucc_mpool_t *mp, void *obj) //NOLINT
{
    ucc_coll_task_t *task = obj;

    ucc_coll_task_destruct(task);
}

struct ucc_mpool_ops ucc_coll_task_mpool_ops = {
    .chunk_alloc   = ucc_mpool_hugetlb_malloc,
    .chunk_release = ucc_mpool_hugetlb_free,
    .obj_init      = ucc_coll_task_mpool_obj_init,
    .obj_cleanup   = ucc_coll_task_mpool_obj_cleanup
};

static ucc_status_t ucc_event_manager_init(ucc_coll_task_t *task)
{
    ucc_event_manager_t *em;

    ucc_list_for_each(em, &task->em_list, list_elem) {
        em->n_listeners = 0;
    }
    return UCC_OK;
}

#ifdef ENABLE_GTEST
/* Test-only fault-injection hook, read on every ucc_event_manager_subscribe()
   call, potentially from multiple scheduler threads. Keep the access atomic;
   tests must restore it to NULL (the default) when done. */
static ucc_status_t (*_Atomic ucc_event_manager_subscribe_fault_cb)(void);

void ucc_event_manager_set_subscribe_fault_cb(ucc_status_t (*cb)(void))
{
    atomic_store_explicit(&ucc_event_manager_subscribe_fault_cb, cb,
                          memory_order_relaxed);
}
#endif

ucc_status_t ucc_event_manager_subscribe(ucc_coll_task_t *parent_task,
                                         ucc_event_t event, ucc_coll_task_t *task,
                                         ucc_task_event_handler_p handler)
{
#ifdef ENABLE_GTEST
    ucc_status_t (*fault_cb)(void) =
        atomic_load_explicit(&ucc_event_manager_subscribe_fault_cb,
                             memory_order_relaxed);
    ucc_status_t status;
#endif
    ucc_event_manager_t *em;

#ifdef ENABLE_GTEST
    if (ucc_unlikely(fault_cb != NULL)) {
        status = fault_cb();
        if (ucc_unlikely(status != UCC_OK)) {
            return status;
        }
    }
#endif

    ucc_list_for_each(em, &parent_task->em_list, list_elem) {
        if (em->n_listeners < MAX_LISTENERS) {
        set:
            em->listeners[em->n_listeners].task    = task;
            em->listeners[em->n_listeners].event   = event;
            em->listeners[em->n_listeners].handler = handler;
            em->n_listeners++;
            return UCC_OK;
        }
    }
    em              = ucc_malloc(sizeof(*em), "em");
    if (ucc_unlikely(!em)) {
        ucc_error("failed to allocate %zd bytes for event_manager", sizeof(*em));
        return UCC_ERR_NO_MEMORY;
    }
    em->n_listeners = 0;
    ucc_list_add_tail(&parent_task->em_list, &em->list_elem);
    goto set;
}

void ucc_coll_task_construct(ucc_coll_task_t *task)
{
    ucc_list_head_init(&task->em_list);
}

void ucc_coll_task_destruct(ucc_coll_task_t *task)
{
    ucc_event_manager_t *em, *m;

    ucc_list_for_each_safe(em, m, &task->em_list, list_elem) {
        ucc_list_del(&em->list_elem);
        free(em);
    }
}

ucc_status_t ucc_dummy_post(ucc_coll_task_t *task)
{
    task->status = UCC_OK;
    return ucc_task_complete(task);
}

ucc_status_t ucc_dummy_finalize(ucc_coll_task_t *task)
{
    ucc_mpool_put(task);
    return UCC_OK;
}

/* NOLINTNEXTLINE task argument is not used*/
void ucc_dummy_progress(ucc_coll_task_t *task)
{
    /* this function should never be called */
    ucc_assert_always(0);
}

ucc_status_t ucc_coll_task_init(ucc_coll_task_t *task,
                                ucc_base_coll_args_t *bargs,
                                ucc_base_team_t *team)
{
    task->flags                = 0;
    task->ee                   = NULL;
    task->team                 = team;
    task->n_deps               = 0;
    task->n_deps_satisfied     = 0;
    task->bargs.args.mask      = 0;
    task->schedule             = NULL;
    task->executor             = NULL;
    task->super.status         = UCC_OPERATION_INITIALIZED;
    task->triggered_post_setup = NULL;
    task->triggered_post       = ucc_triggered_post;
    task->post                 = ucc_dummy_post;
    task->finalize             = ucc_dummy_finalize;
    task->progress             = ucc_dummy_progress;

    // Prevent asymmetric memory copy-out of garbage address at task complete
    task->bargs.asymmetric_save_info.scratch = NULL;

    if (bargs) {
        memcpy(&task->bargs, bargs, sizeof(*bargs));
    }
    ucc_lf_queue_init_elem(&task->lf_elem);
    return ucc_event_manager_init(task);
}

ucc_status_t ucc_coll_task_get_executor(ucc_coll_task_t *task,
                                        ucc_ee_executor_t **exec)
{
    ucc_status_t st = UCC_OK;

    if (task->executor == NULL) {
        if (ucc_unlikely(!task->schedule)) {
            ucc_error("executor wasn't initialized for the collective");
            return UCC_ERR_INVALID_PARAM;
        }
        st = ucc_coll_task_get_executor(&task->schedule->super,
                                        &task->executor);
    }

    *exec = task->executor;
    return st;
}

static ucc_status_t ucc_task_error_handler(ucc_coll_task_t *parent_task,
                                           ucc_coll_task_t *task)
{
    ucc_event_manager_t *em;
    ucc_coll_task_t     *listener;
    int                  i;

    task->super.status = parent_task->super.status;

    ucc_list_for_each(em, &parent_task->em_list, list_elem) {
        for (i = 0; i < em->n_listeners; i++) {
            listener = em->listeners[i].task;
            if (listener->super.status != parent_task->super.status) {
                /* status has not been propagated yet */
                ucc_task_error_handler(task, listener);
            }
        }
    }
    return UCC_OK;
}

static ucc_status_t
ucc_schedule_completed_handler(ucc_coll_task_t *parent_task,
                               ucc_coll_task_t *task);

static void ucc_task_error_notify(ucc_coll_task_t *parent_task, int cancelled);

/* The plain schedule of a failed task keeps the first error it is told of */
static ucc_schedule_t *ucc_schedule_set_error(ucc_coll_task_t *task,
                                              ucc_status_t     status)
{
    ucc_schedule_t *schedule = task->schedule;
    ucc_status_t    old      = UCC_INPROGRESS;
    ucc_status_t    cur;

    /* pipelined schedules restart fragments; they keep the error handler */
    if (!schedule ||
        (schedule->super.flags & UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE)) {
        return NULL;
    }
    /* tasks can fail on several threads at once */
    while (old >= 0) {
        cur = (ucc_status_t)ucc_atomic_cswap32(
            (uint32_t *)&schedule->super.status, (uint32_t)old,
            (uint32_t)status);
        if (cur == old) {
            break;
        }
        old = cur;
    }
    return schedule;
}

/* A dependent of a failed task never runs: it fails with the same status.
   It counts once, also when several failed dependencies reach it. */
static void ucc_task_cancel(ucc_coll_task_t *parent, ucc_coll_task_t *task,
                            ucc_status_t status)
{
    if (task->super.status < 0) {
        return;
    }
    task->status       = status;
    task->super.status = status;
    /* a run-on-error dependent posted after it inherits this start time */
    task->start_time   = parent->start_time;
    ucc_task_error_notify(task, 1);
    ucc_schedule_task_failed(task, status);
}

/* Error of a failed (or cancelled) task reaches its listeners. Dependents in
   the same schedule are cancelled, or posted with ABORT if they run on error;
   other listeners keep the error handler. */
static void ucc_task_error_notify(ucc_coll_task_t *parent_task, int cancelled)
{
    ucc_event_manager_t *em;
    ucc_em_listener_t   *l;
    ucc_status_t         status;
    int                  i;

    /* before any dependent runs, so a later error cannot take its place */
    ucc_schedule_set_error(parent_task, parent_task->status);
    ucc_list_for_each(em, &parent_task->em_list, list_elem) {
        for (i = 0; i < em->n_listeners; i++) {
            l = &em->listeners[i];
            if ((l->handler == ucc_schedule_completed_handler) ||
                (l->task->schedule == (ucc_schedule_t *)parent_task)) {
                continue; /* counted, or a task of the failed schedule */
            }
            if (((l->handler != ucc_task_start_handler) &&
                 (l->handler != ucc_dependency_handler)) ||
                !parent_task->schedule ||
                (l->task->schedule != parent_task->schedule)) {
                ucc_task_error_handler(parent_task, l->task);
                continue;
            }
            if (!cancelled && (l->event != UCC_EVENT_COMPLETED)) {
                continue; /* fired when the parent started */
            }
            if (l->task->flags & UCC_COLL_TASK_FLAG_RUN_ON_ERROR) {
                /* peers that saw no error wait for it in its protocol */
                l->task->flags |= UCC_COLL_TASK_FLAG_ABORT;
                status          = l->handler(parent_task, l->task);
                if (ucc_unlikely(status < 0)) {
                    /* a failed abort-mode post counts as a failed task */
                    ucc_task_cancel(parent_task, l->task, status);
                }
                continue;
            }
            ucc_task_cancel(parent_task, l->task, parent_task->status);
        }
    }
}

ucc_status_t ucc_event_manager_notify(ucc_coll_task_t *parent_task,
                                      ucc_event_t event)
{
    ucc_event_manager_t *em;
    ucc_coll_task_t     *task;
    ucc_status_t         status;
    int                  i;

    if (ucc_unlikely(event == UCC_EVENT_ERROR)) {
        ucc_task_error_notify(parent_task, 0);
        return UCC_OK;
    }
    ucc_list_for_each(em, &parent_task->em_list, list_elem) {
        for (i = 0; i < em->n_listeners; i++) {
            task = em->listeners[i].task;
            if (em->listeners[i].event == event) {
                status = em->listeners[i].handler(parent_task, task);
                if (ucc_unlikely(status != UCC_OK)) {
                    return status;
                }
                if (event == UCC_EVENT_COMPLETED_SCHEDULE) {
                    /* the only listener is the schedule of parent_task. It can
                       complete and be finalized by the user from the completion
                       callback, which returns parent_task to the mpool. Another
                       thread can then reuse it with new listeners: don't touch
                       its em list anymore */
                    return UCC_OK;
                }
            }
        }
    }
    return UCC_OK;
}

static ucc_status_t
ucc_schedule_completed_handler(ucc_coll_task_t *parent_task, //NOLINT
                               ucc_coll_task_t *task)
{
    ucc_schedule_t *self = ucc_container_of(task, ucc_schedule_t, super);
    uint32_t        n_completed_tasks;

    n_completed_tasks = ucc_atomic_fadd32(&self->n_completed_tasks, 1);

    if (n_completed_tasks + 1 == self->n_tasks) {
        if (self->super.status >= 0) {
            self->super.status = UCC_OK;
        }
        ucc_task_complete(&self->super);
    }
    return UCC_OK;
}

ucc_status_t ucc_schedule_task_failed(ucc_coll_task_t *task,
                                      ucc_status_t status)
{
    ucc_schedule_t *schedule = ucc_schedule_set_error(task, status);
    ucc_schedule_t *s;

    if (!schedule) {
        return status;
    }
    /* a pipelined schedule does not count a failed fragment */
    for (s = schedule;
         s && !(s->super.flags & UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE);
         s = s->super.schedule) {
    }
    ucc_schedule_completed_handler(task, &schedule->super);
    return s ? status : UCC_OK;
}

ucc_status_t ucc_schedule_init(ucc_schedule_t *schedule,
                               ucc_base_coll_args_t *bargs,
                               ucc_base_team_t *team)
{
    ucc_status_t status;

    status                = ucc_coll_task_init(&schedule->super, bargs, team);
    schedule->super.flags |= UCC_COLL_TASK_FLAG_IS_SCHEDULE;
    schedule->ctx         = team->context->ucc_context;
    schedule->n_tasks     = 0;
    return status;
}

ucc_status_t ucc_schedule_add_task(ucc_schedule_t *schedule,
                                   ucc_coll_task_t *task)
{
    ucc_status_t status;

    status = ucc_event_manager_subscribe(task, UCC_EVENT_COMPLETED_SCHEDULE,
                                         &schedule->super,
                                         ucc_schedule_completed_handler);
    task->schedule                       = schedule;
    schedule->tasks[schedule->n_tasks++] = task;
    if (task->flags & UCC_COLL_TASK_FLAG_EXECUTOR) {
        schedule->super.flags |= UCC_COLL_TASK_FLAG_EXECUTOR;
    }
    return status;
}

ucc_status_t ucc_schedule_start(ucc_coll_task_t *task)
{
    ucc_schedule_t *schedule = ucc_derived_of(task, ucc_schedule_t);
    int             is_frag;
    uint32_t        i;

    schedule->n_completed_tasks  = 0;
    schedule->super.status       = UCC_INPROGRESS;
    schedule->super.super.status = UCC_INPROGRESS;
    /* a restart posts every task in normal mode (pipelined: no tasks[]) */
    if (!(task->flags & UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE)) {
        /* fragments count dependencies across restarts, their counters are
           reset by ucc_schedule_pipelined_post() */
        is_frag = task->schedule && (task->schedule->super.flags &
                                     UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE);
        for (i = 0; i < schedule->n_tasks; i++) {
            schedule->tasks[i]->flags &= ~UCC_COLL_TASK_FLAG_ABORT;
            if (!is_frag) {
                schedule->tasks[i]->n_deps_satisfied = 0;
            }
        }
    }
    return ucc_event_manager_notify(&schedule->super,
                                    UCC_EVENT_SCHEDULE_STARTED);
}

ucc_status_t ucc_task_start_handler(ucc_coll_task_t *parent,
                                    ucc_coll_task_t *task)
{
    task->start_time = parent->start_time;
    return task->post(task);
}

ucc_status_t ucc_schedule_finalize(ucc_coll_task_t *task)
{
    ucc_schedule_t *schedule       = ucc_derived_of(task, ucc_schedule_t);
    ucc_status_t    status_overall = UCC_OK;
    ucc_status_t    status;
    int             i;

    for (i = 0; i < schedule->n_tasks; i++) {
        if (schedule->tasks[i]->finalize) {
            status = schedule->tasks[i]->finalize(schedule->tasks[i]);
            if (UCC_OK != status) {
                status_overall = status;
            }
        }
    }
    return status_overall;
}
