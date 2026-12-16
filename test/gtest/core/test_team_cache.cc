/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */
extern "C" {
#include "core/ucc_team_cache.h"
#include "core/ucc_team.h"
#include "core/ucc_context.h"
#include "utils/ucc_spinlock.h"
#include "components/cl/basic/cl_basic.h"
}
#include <common/test.h>
#include <common/test_ucc.h>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <atomic>
#include <random>

/* RAII guard: snapshots an env var on construction and restores it on
   destruction so a test that sets a knob cannot leak it into later tests. */
class ScopedEnv {
public:
    explicit ScopedEnv(const char *name) : m_name(name), m_had(false)
    {
        const char *v = getenv(name);
        if (v != NULL) {
            m_had   = true;
            m_value = v;
        }
    }
    ~ScopedEnv()
    {
        if (m_had) {
            setenv(m_name.c_str(), m_value.c_str(), 1);
        } else {
            unsetenv(m_name.c_str());
        }
    }
private:
    std::string m_name, m_value;
    bool        m_had;
};

/* Unit tests for the team-cache identity (build/hash/equal/free), the
   cacheability policy and the locked cache API, with no MPI job. */

/* CB closure returning member[ep] from a heap vector (mimics OMPI coll/ucc's
   rank_map_cb); freeable after build to prove identity does not retain it. */
struct cb_ctx {
    std::vector<ucc_rank_t> members;
};

static uint64_t member_cb(uint64_t ep, void *ctx)
{
    cb_ctx *c = static_cast<cb_ctx *>(ctx);
    return (uint64_t)c->members[ep];
}

static ucc_team_params_t make_cb_params(cb_ctx *ctx, ucc_rank_t self_ep)
{
    ucc_team_params_t p;
    memset(&p, 0, sizeof(p));
    p.mask             = UCC_TEAM_PARAM_FIELD_EP_MAP | UCC_TEAM_PARAM_FIELD_EP;
    p.ep               = self_ep;
    p.ep_map.type      = UCC_EP_MAP_CB;
    p.ep_map.ep_num    = ctx->members.size();
    p.ep_map.cb.cb     = member_cb;
    p.ep_map.cb.cb_ctx = ctx;
    return p;
}

/* ARRAY+OOB style, as OpenSHMEM scoll/ucc passes it: a user-owned array. */
static ucc_team_params_t make_array_params(
    ucc_rank_t *arr, ucc_rank_t size, ucc_rank_t self_ep)
{
    ucc_team_params_t p;
    memset(&p, 0, sizeof(p));
    p.mask                   = UCC_TEAM_PARAM_FIELD_EP_MAP |
                               UCC_TEAM_PARAM_FIELD_EP;
    p.ep                     = self_ep;
    p.ep_map.type            = UCC_EP_MAP_ARRAY;
    p.ep_map.ep_num          = size;
    p.ep_map.array.map       = arr;
    p.ep_map.array.elem_size = sizeof(ucc_rank_t);
    return p;
}

static ucc_team_params_t make_strided_params(
    uint64_t start, int64_t stride, ucc_rank_t size, ucc_rank_t self_ep)
{
    ucc_team_params_t p;
    memset(&p, 0, sizeof(p));
    p.mask                  = UCC_TEAM_PARAM_FIELD_EP_MAP |
                              UCC_TEAM_PARAM_FIELD_EP;
    p.ep                    = self_ep;
    p.ep_map.type           = UCC_EP_MAP_STRIDED;
    p.ep_map.ep_num         = size;
    p.ep_map.strided.start  = start;
    p.ep_map.strided.stride = stride;
    return p;
}

/* ARRAY membership plus a caller-supplied external team id (FIELD_ID), as an
   MPI communicator passes its context id. */
static ucc_team_params_t make_array_id_params(
    ucc_rank_t *arr, ucc_rank_t size, ucc_rank_t self_ep, uint64_t id)
{
    ucc_team_params_t p = make_array_params(arr, size, self_ep);
    p.mask |= UCC_TEAM_PARAM_FIELD_ID;
    p.id = id;
    return p;
}

/* Zero-init an identity and build it from @p, asserting success.  Callers must
   ucc_team_cache_identity_free the result. */
static void build_identity(
    const ucc_team_params_t &p, ucc_team_cache_identity_t &id)
{
    memset(&id, 0, sizeof(id));
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p, &id));
}

/* Assert two params materialize to an equal identity (same hash AND
   exact-compare equal).  Frees both identities. */
static void expect_identities_equal(
    const ucc_team_params_t &pa, const ucc_team_params_t &pb)
{
    ucc_team_cache_identity_t a, b;
    build_identity(pa, a);
    build_identity(pb, b);
    EXPECT_EQ(a.hash, b.hash);
    EXPECT_NE(0, ucc_team_cache_identity_equal(&a, &b));
    ucc_team_cache_identity_free(&a);
    ucc_team_cache_identity_free(&b);
}

class test_team_cache : public ucc::test {};

/* Identical membership + DIFFERENT external ids must NOT be full-equal (no
   dormant reuse across id/tag domains), but must stay membership-equal so
   coexistence/derived detection finds the live parent.  Same id -> fully equal. */
UCC_TEST_F(test_team_cache, external_id_isolates_dormant_reuse)
{
    ucc_rank_t                arr[4] = {0, 1, 2, 3};
    ucc_team_params_t         p3     = make_array_id_params(arr, 4, 1, 3);
    ucc_team_params_t         p3b    = make_array_id_params(arr, 4, 1, 3);
    ucc_team_params_t         p5     = make_array_id_params(arr, 4, 1, 5);

    ucc_team_cache_identity_t a, b, c;
    build_identity(p3, a);
    build_identity(p3b, b);
    build_identity(p5, c);

    /* Membership-only hash: all three share a hash bucket. */
    EXPECT_EQ(a.hash, b.hash);
    EXPECT_EQ(a.hash, c.hash);

    /* Same members + same id -> full match; different id -> no full match. */
    EXPECT_NE(0, ucc_team_cache_identity_equal(&a, &b));
    EXPECT_EQ(0, ucc_team_cache_identity_equal(&a, &c));
    /* Membership matches regardless of id (derived/coexistence detection). */
    EXPECT_NE(0, ucc_team_cache_identity_equal_membership(&a, &c));

    ucc_team_cache_identity_free(&a);
    ucc_team_cache_identity_free(&b);
    ucc_team_cache_identity_free(&c);
}

/* Identity ignores ep_map style / closure pointers: two CB closures, CB vs
   ARRAY, and FULL/STRIDED(0,1) vs ARRAY [0..size) all produce an equal identity. */
UCC_TEST_F(test_team_cache, cross_style_cb_vs_array_equal)
{
    ucc_rank_t same[4] = {3, 5, 7, 9};
    expect_identities_equal(
        make_array_params(same, 4, 1), make_array_params(same, 4, 1));

    /* Two distinct CB closures materializing the same members. */
    cb_ctx c1, c2;
    c1.members = {2, 4, 6, 8};
    c2.members = {2, 4, 6, 8};
    expect_identities_equal(make_cb_params(&c1, 0), make_cb_params(&c2, 0));

    /* Cross-style: EP_MAP CB (coll/ucc) vs EP_MAP_ARRAY (scoll/ucc). */
    cb_ctx c;
    c.members          = {10, 20, 30};
    ucc_rank_t arr3[3] = {10, 20, 30};
    expect_identities_equal(
        make_cb_params(&c, 2), make_array_params(arr3, 3, 2));

    /* CB / ARRAY / FULL / STRIDED(0,1) over [0..5) must all be equal. */
    ucc_rank_t arr[5] = {0, 1, 2, 3, 4};
    cb_ctx     c5;
    c5.members             = {0, 1, 2, 3, 4};
    ucc_team_params_t pcb  = make_cb_params(&c5, 0);
    ucc_team_params_t parr = make_array_params(arr, 5, 0);
    ucc_team_params_t pstr = make_strided_params(0, 1, 5, 0);

    ucc_team_params_t pfull;
    memset(&pfull, 0, sizeof(pfull));
    pfull.mask          = UCC_TEAM_PARAM_FIELD_EP_MAP | UCC_TEAM_PARAM_FIELD_EP;
    pfull.ep            = 0;
    pfull.ep_map.type   = UCC_EP_MAP_FULL;
    pfull.ep_map.ep_num = 5;

    ucc_team_cache_identity_t cb, a, b, full;
    build_identity(pcb, cb);
    build_identity(parr, a);
    build_identity(pstr, b);
    build_identity(pfull, full);

    EXPECT_NE(0, ucc_team_cache_identity_equal(&a, &cb));
    EXPECT_NE(0, ucc_team_cache_identity_equal(&a, &b));
    EXPECT_NE(0, ucc_team_cache_identity_equal(&a, &full));

    ucc_team_cache_identity_free(&cb);
    ucc_team_cache_identity_free(&a);
    ucc_team_cache_identity_free(&b);
    ucc_team_cache_identity_free(&full);
}

/* Freeing/mutating the caller's closure and user array after build does not
   change the identity (params are materialized, not retained). */
UCC_TEST_F(test_team_cache, identity_owns_materialized_members)
{
    cb_ctx *c       = new cb_ctx();
    c->members      = {11, 13, 17, 19};

    ucc_rank_t *arr = (ucc_rank_t *)malloc(4 * sizeof(ucc_rank_t));
    ASSERT_NE(nullptr, arr);
    arr[0]                         = 11;
    arr[1]                         = 13;
    arr[2]                         = 17;
    arr[3]                         = 19;

    ucc_team_params_t         pcb  = make_cb_params(c, 3);
    ucc_team_params_t         parr = make_array_params(arr, 4, 3);

    ucc_team_cache_identity_t from_cb, from_arr, ref;
    build_identity(pcb, from_cb);
    build_identity(parr, from_arr);

    ucc_rank_t        refarr[4] = {11, 13, 17, 19};
    ucc_team_params_t pref      = make_array_params(refarr, 4, 3);
    build_identity(pref, ref);

    /* Destroy/mutate the caller-owned inputs. */
    delete c;
    arr[0] = 999;
    arr[2] = 42;
    free(arr);

    EXPECT_EQ(ref.hash, from_cb.hash);
    EXPECT_EQ(ref.hash, from_arr.hash);
    EXPECT_NE(0, ucc_team_cache_identity_equal(&ref, &from_cb));
    EXPECT_NE(0, ucc_team_cache_identity_equal(&ref, &from_arr));

    ucc_team_cache_identity_free(&from_cb);
    ucc_team_cache_identity_free(&from_arr);
    ucc_team_cache_identity_free(&ref);
}

/* Differing membership -> not equal (size, self_ep, array contents, stride). */
UCC_TEST_F(test_team_cache, differing_membership_not_equal)
{
    ucc_rank_t                base[4]     = {1, 2, 3, 4};
    ucc_rank_t                diff_val[4] = {1, 2, 3, 5};
    ucc_rank_t                diff_len[3] = {1, 2, 3};

    ucc_team_params_t         pbase       = make_array_params(base, 4, 1);
    ucc_team_params_t         pval        = make_array_params(diff_val, 4, 1);
    ucc_team_params_t         plen        = make_array_params(diff_len, 3, 1);
    ucc_team_params_t         pep         = make_array_params(base, 4, 2);
    ucc_team_params_t         pstr1       = make_strided_params(0, 1, 4, 0);
    ucc_team_params_t         pstr2       = make_strided_params(0, 2, 4, 0);

    ucc_team_cache_identity_t base_id, val_id, len_id, ep_id, s1, s2;
    build_identity(pbase, base_id);
    build_identity(pval, val_id);
    build_identity(plen, len_id);
    build_identity(pep, ep_id);
    build_identity(pstr1, s1);
    build_identity(pstr2, s2);

    EXPECT_EQ(0, ucc_team_cache_identity_equal(&base_id, &val_id));
    EXPECT_EQ(0, ucc_team_cache_identity_equal(&base_id, &len_id));
    EXPECT_EQ(0, ucc_team_cache_identity_equal(&base_id, &ep_id));
    EXPECT_EQ(0, ucc_team_cache_identity_equal(&s1, &s2));

    ucc_team_cache_identity_free(&base_id);
    ucc_team_cache_identity_free(&val_id);
    ucc_team_cache_identity_free(&len_id);
    ucc_team_cache_identity_free(&ep_id);
    ucc_team_cache_identity_free(&s1);
    ucc_team_cache_identity_free(&s2);
}

/* is_cacheable: true only when every set field is one the identity covers;
   EP_LIST and fields added later are not. */
UCC_TEST_F(test_team_cache, is_cacheable_policy)
{
    ucc_rank_t        arr[2] = {0, 1};
    ucc_team_params_t p      = make_array_params(arr, 2, 0);

    /* Without a requested id the team would take its id from the pool */
    EXPECT_EQ(0, ucc_team_cache_is_cacheable(&p));
    p = make_array_id_params(arr, 2, 0, 0);
    EXPECT_NE(0, ucc_team_cache_is_cacheable(&p));

    ucc_team_params_t pknown = p;
    pknown.mask |= UCC_TEAM_PARAM_FIELD_EP_RANGE |
                   UCC_TEAM_PARAM_FIELD_TEAM_SIZE |
                   UCC_TEAM_PARAM_FIELD_OOB | UCC_TEAM_PARAM_FIELD_ID |
                   UCC_TEAM_PARAM_FIELD_FLAGS;
    EXPECT_NE(0, ucc_team_cache_is_cacheable(&pknown));

    /* An id too large to be a team id is not cached */
    pknown.id = UCC_TEAM_ID_MAX;
    EXPECT_NE(0, ucc_team_cache_is_cacheable(&pknown));
    pknown.id = (uint64_t)UCC_TEAM_ID_MAX + 1;
    EXPECT_EQ(0, ucc_team_cache_is_cacheable(&pknown));

    const uint64_t optional[] = {
        UCC_TEAM_PARAM_FIELD_ORDERING,
        UCC_TEAM_PARAM_FIELD_OUTSTANDING_COLLS,
        UCC_TEAM_PARAM_FIELD_SYNC_TYPE,
        UCC_TEAM_PARAM_FIELD_P2P_CONN,
        UCC_TEAM_PARAM_FIELD_MEM_PARAMS,
        UCC_TEAM_PARAM_FIELD_EP_LIST,
        UCC_TEAM_PARAM_FIELD_FLAGS << 1, /* a field this code does not know */
    };
    for (size_t i = 0; i < sizeof(optional) / sizeof(optional[0]); i++) {
        ucc_team_params_t po = p;
        po.mask |= optional[i];
        EXPECT_EQ(0, ucc_team_cache_is_cacheable(&po))
            << "optional field index " << i << " should block caching";
    }
}

/* Team flags are part of the identity: same members, other flags, no match */
UCC_TEST_F(test_team_cache, identity_covers_flags)
{
    ucc_rank_t                arr[2] = {0, 1};
    ucc_team_params_t         p      = make_array_params(arr, 2, 0);
    ucc_team_params_t         pf     = p;
    ucc_team_cache_identity_t a, b, c;

    pf.mask |= UCC_TEAM_PARAM_FIELD_FLAGS;
    pf.flags = UCC_TEAM_FLAG_COLL_WORK_BUFFER;
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p, &a));
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&pf, &b));
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&pf, &c));

    EXPECT_NE(a.hash, b.hash);
    EXPECT_EQ(0, ucc_team_cache_identity_equal(&a, &b));
    EXPECT_EQ(0, ucc_team_cache_identity_equal_membership(&a, &b));
    EXPECT_NE(0, ucc_team_cache_identity_equal(&b, &c));

    ucc_team_cache_identity_free(&a);
    ucc_team_cache_identity_free(&b);
    ucc_team_cache_identity_free(&c);
}

/* Build a lookup key from ARRAY membership + external id. */
static void build_id_key(
    ucc_rank_t *arr, ucc_rank_t size, ucc_rank_t self_ep, uint64_t id,
    ucc_team_cache_identity_t &key)
{
    ucc_team_params_t p = make_array_id_params(arr, size, self_ep, id);
    build_identity(p, key);
}

/* RAII wrapper for ucc_team_cache_init/destroy; args match ucc_team_cache_init.
   Implicitly usable as a ucc_team_cache_t*. */
struct ScopedCache {
    ucc_team_cache_t *cache = nullptr;

    ScopedCache(uint32_t max_size, int disable_linear_check)
    {
        EXPECT_EQ(UCC_OK,
                  ucc_team_cache_init(&cache, max_size, disable_linear_check));
    }
    ~ScopedCache()
    {
        ucc_team_cache_destroy(cache);
    }

    operator ucc_team_cache_t *() const
    {
        return cache;
    }
    ucc_team_cache_t *operator->() const
    {
        return cache;
    }
};

static ucc_status_t insert_dormant(ucc_team_cache_t *cache, ucc_team_t *team)
{
    return ucc_team_cache_insert(cache, team, UCC_TEAM_CACHE_STATE_DORMANT);
}

static bool team_on_list(ucc_list_link_t *head, ucc_team_t *team)
{
    ucc_team_t *t;
    ucc_list_for_each (t, head, cache_link) {
        if (t == team) {
            return true;
        }
    }
    return false;
}

/* State setter list matrix: LIVE -> DORMANT -> LIVE -> NONE.
   Asserts the team is on exactly one list (or none at the end) at each step. */
UCC_TEST_F(test_team_cache, set_state_moves_between_lists)
{
    ScopedCache cache(16, 0);

    ucc_team_t  team;
    memset(&team, 0, sizeof(team));
    ucc_list_head_init(&team.cache_link);

    EXPECT_FALSE(team_on_list(&cache->live, &team));
    EXPECT_FALSE(team_on_list(&cache->dormant, &team));

    ucc_team_cache_set_state(cache, &team, UCC_TEAM_CACHE_STATE_LIVE);
    EXPECT_TRUE(team_on_list(&cache->live, &team));
    EXPECT_FALSE(team_on_list(&cache->dormant, &team));
    EXPECT_FALSE(ucc_list_is_empty(&cache->live));

    ucc_team_cache_set_state(cache, &team, UCC_TEAM_CACHE_STATE_DORMANT);
    EXPECT_FALSE(team_on_list(&cache->live, &team));
    EXPECT_TRUE(team_on_list(&cache->dormant, &team));
    EXPECT_TRUE(ucc_list_is_empty(&cache->live));
    EXPECT_FALSE(ucc_list_is_empty(&cache->dormant));

    ucc_team_cache_set_state(cache, &team, UCC_TEAM_CACHE_STATE_LIVE);
    EXPECT_TRUE(team_on_list(&cache->live, &team));
    EXPECT_FALSE(team_on_list(&cache->dormant, &team));

    ucc_team_cache_set_state(cache, &team, UCC_TEAM_CACHE_STATE_NONE);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, team.cache_state);
    EXPECT_FALSE(team_on_list(&cache->live, &team));
    EXPECT_FALSE(team_on_list(&cache->dormant, &team));
    EXPECT_TRUE(ucc_list_is_empty(&cache->live));
    EXPECT_TRUE(ucc_list_is_empty(&cache->dormant));
}

/* The cache API tests use bare stub teams with only the cache fields
   initialized; they never call create_post. */

/* Allocate and minimally initialize a stub team */
static ucc_team_t *alloc_stub_team(void)
{
    ucc_team_t *t = (ucc_team_t *)ucc_calloc(1, sizeof(*t), "stub team");
    if (!t) {
        return nullptr;
    }
    t->cache_state = UCC_TEAM_CACHE_STATE_NONE;
    ucc_list_head_init(&t->cache_link);
    ucc_list_head_init(&t->bucket_link);
    memset(&t->cache_identity, 0, sizeof(t->cache_identity));
    return t;
}

static void free_stub_team(ucc_team_t *t)
{
    ucc_team_cache_identity_free(&t->cache_identity);
    ucc_free(t);
}

/* Detach a stub team from the table + registry.  Caller must hold cache->lock. */
static void erase_stub(ucc_team_cache_t *cache, ucc_team_t *t)
{
    ucc_team_cache_table_erase(cache, t);
    ucc_team_cache_set_state(cache, t, UCC_TEAM_CACHE_STATE_NONE);
}

/* Lock, erase, unlock, and free each team - the common stub teardown. */
static void erase_and_free(
    ucc_team_cache_t *cache, std::initializer_list<ucc_team_t *> teams)
{
    ucc_spin_lock(&cache->lock);
    for (ucc_team_t *t : teams) {
        erase_stub(cache, t);
    }
    ucc_spin_unlock(&cache->lock);
    for (ucc_team_t *t : teams) {
        free_stub_team(t);
    }
}

/* lookup does not return a LIVE team */
UCC_TEST_F(test_team_cache, lookup_does_not_return_live)
{
    ScopedCache       cache(16, 0);

    ucc_rank_t        arr[3] = {2, 4, 6};
    ucc_team_params_t p      = make_array_params(arr, 3, 0);

    ucc_team_t       *team   = alloc_stub_team();
    ASSERT_NE(nullptr, team);
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p, &team->cache_identity));

    ucc_team_cache_identity_t key;
    build_identity(p, key);

    ucc_spin_lock(&cache->lock);
    ASSERT_EQ(UCC_OK, ucc_team_cache_insert(cache, team,
                                            UCC_TEAM_CACHE_STATE_LIVE));
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, team->cache_state);
    ucc_team_t *found = ucc_team_cache_lookup(cache, &key);
    ucc_spin_unlock(&cache->lock);

    EXPECT_EQ(nullptr, found);
    EXPECT_EQ(0u, cache->stats.hits);

    ucc_team_cache_identity_free(&key);
    /* Release team back to dormant so erase_and_free can clean it up. */
    ucc_spin_lock(&cache->lock);
    ucc_team_cache_set_state(cache, team, UCC_TEAM_CACHE_STATE_DORMANT);
    ucc_spin_unlock(&cache->lock);
    erase_and_free(cache, {team});
}

/* Full-cache skip: second insert into a full max_size==1 cache stays NONE. */
UCC_TEST_F(test_team_cache, full_cache_skip)
{
    ScopedCache       cache(1, 0);

    ucc_rank_t        arr1[2] = {0, 1};
    ucc_rank_t        arr2[2] = {2, 3};
    ucc_team_params_t p1      = make_array_params(arr1, 2, 0);
    ucc_team_params_t p2      = make_array_params(arr2, 2, 0);

    ucc_team_t       *t1      = alloc_stub_team();
    ucc_team_t       *t2      = alloc_stub_team();
    ASSERT_NE(nullptr, t1);
    ASSERT_NE(nullptr, t2);

    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p1, &t1->cache_identity));
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p2, &t2->cache_identity));

    ucc_spin_lock(&cache->lock);
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t1));
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, t1->cache_state);
    EXPECT_EQ(1u, cache->size);

    EXPECT_EQ(UCC_OK, insert_dormant(cache, t2));
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, t2->cache_state);
    EXPECT_EQ(1u, cache->size);
    ucc_spin_unlock(&cache->lock);

    erase_and_free(
        cache, {t1});   /* t1 was inserted (DORMANT); remove before free */
    free_stub_team(t2); /* t2 was not inserted (NONE); free directly */
}

/* A duplicate identity is found on the bucket chain and is left uncached. */
UCC_TEST_F(test_team_cache, duplicate_identity_skips_insert)
{
    ScopedCache       cache(16, 0);

    ucc_rank_t        arr[3] = {5, 6, 7};
    ucc_team_params_t p      = make_array_params(arr, 3, 0);

    ucc_team_t       *t1     = alloc_stub_team();
    ucc_team_t       *t2     = alloc_stub_team();
    ASSERT_NE(nullptr, t1);
    ASSERT_NE(nullptr, t2);

    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p, &t1->cache_identity));
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p, &t2->cache_identity));

    ucc_spin_lock(&cache->lock);
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t1));
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t2));
    ucc_spin_unlock(&cache->lock);

    EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, t1->cache_state);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, t2->cache_state);
    EXPECT_EQ(1u, cache->size);
    EXPECT_EQ(1u, cache->stats.inserts);

    erase_and_free(cache, {t1});
    free_stub_team(t2);
}

/* LIVE <-> DORMANT transitions and their effect on the lookup */
UCC_TEST_F(test_team_cache, live_dormant_transitions)
{
    ScopedCache       cache(16, 0);

    ucc_rank_t        arr[2] = {0, 1};
    ucc_team_params_t p      = make_array_params(arr, 2, 0);

    ucc_team_t       *team   = alloc_stub_team();
    ASSERT_NE(nullptr, team);
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p, &team->cache_identity));

    ucc_team_cache_identity_t key;
    build_identity(p, key);

    ucc_spin_lock(&cache->lock);
    ASSERT_EQ(UCC_OK, insert_dormant(cache, team));
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, team->cache_state);

    /* An adopted team is not offered again */
    ucc_team_cache_set_state(cache, team, UCC_TEAM_CACHE_STATE_LIVE);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, team->cache_state);
    EXPECT_EQ(nullptr, ucc_team_cache_lookup(cache, &key));

    /* A team that went LIVE then back to DORMANT is look-up-able again. */
    ucc_team_cache_set_state(cache, team, UCC_TEAM_CACHE_STATE_DORMANT);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, team->cache_state);
    EXPECT_EQ(team, ucc_team_cache_lookup(cache, &key));
    ucc_spin_unlock(&cache->lock);

    ucc_team_cache_identity_free(&key);
    erase_and_free(cache, {team});
}

/* ucc_team_destroy must never tear down a handle the cache owns */
UCC_TEST_F(test_team_cache, destroy_rejects_cache_owned_handle)
{
    ucc_context_t *ctxs[1] = {nullptr}; /* never dereferenced on these paths */
    ucc_team_t    *t       = alloc_stub_team();
    ASSERT_NE(nullptr, t);

    t->contexts     = ctxs;
    t->num_contexts = 1;
    t->state        = UCC_TEAM_ACTIVE;
    t->cache_state  = UCC_TEAM_CACHE_STATE_DORMANT;
    EXPECT_EQ(UCC_ERR_INVALID_PARAM, ucc_team_destroy(t));

    /* The stub was never touched, so it is still ours to free */
    EXPECT_EQ(UCC_TEAM_ACTIVE, t->state);
    free_stub_team(t);
}

/* disable=0 (safe): the exact compare rejects a collision as MISS.
   disable=1 (trust-hash): the compare is skipped and the hash match returns. */
UCC_TEST_F(test_team_cache, linear_check_on_rejects_collision)
{
    auto run_collision = [](int disable_linear_check, ucc_rank_t key_len,
                            bool expect_hit) {
        SCOPED_TRACE(
            disable_linear_check ? "disable_linear_check=1 (trust-hash)"
                                 : "disable_linear_check=0 (safe)");
        ScopedCache cache(
            16, disable_linear_check);

        ucc_rank_t  arrA[3] = {1, 2, 3};
        ucc_team_t *teamA   = alloc_stub_team();
        ASSERT_NE(nullptr, teamA);
        ucc_team_params_t pA = make_array_params(arrA, 3, 0);
        ASSERT_EQ(
            UCC_OK, ucc_team_cache_identity_build(&pA, &teamA->cache_identity));

        ucc_spin_lock(&cache->lock);
        ASSERT_EQ(UCC_OK, insert_dormant(cache, teamA));
        ucc_spin_unlock(&cache->lock);
        EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, teamA->cache_state);

        /* Lookup key {7,8,9}; hash overridden to teamA's to force a collision. */
        ucc_rank_t                arrB[3] = {7, 8, 9};
        ucc_team_params_t         pB      = make_array_params(arrB, key_len, 0);
        ucc_team_cache_identity_t keyB;
        build_identity(pB, keyB);

        ASSERT_NE(teamA->cache_identity.hash, keyB.hash);
        keyB.hash = teamA->cache_identity.hash;

        ucc_spin_lock(&cache->lock);
        ucc_team_t *found = ucc_team_cache_lookup(cache, &keyB);
        ucc_spin_unlock(&cache->lock);

        if (expect_hit) {
            EXPECT_EQ(teamA, found);
            EXPECT_EQ(1u, cache->stats.hits);
            EXPECT_EQ(0u, cache->stats.misses);
        } else {
            EXPECT_EQ(nullptr, found);
            EXPECT_EQ(1u, cache->stats.misses);
            EXPECT_EQ(0u, cache->stats.hits);
        }

        ucc_team_cache_identity_free(&keyB);
        erase_and_free(cache, {teamA});
    };

    run_collision(/*disable_linear_check=*/0, 3, /*expect_hit=*/false);
    run_collision(/*disable_linear_check=*/1, 3, /*expect_hit=*/true);
    /* Trust-hash still compares the size: a colliding shorter key misses */
    run_collision(/*disable_linear_check=*/1, 2, /*expect_hit=*/false);
}

/* Trust-hash mode skips the membership compare but NOT the ext_id compare, so a
   dormant team under one ext_id is not re-adopted for a different ext_id. */
UCC_TEST_F(test_team_cache, linear_check_off_still_honors_ext_id)
{
    ScopedCache cache(16, 1);

    ucc_rank_t  arr[3] = {1, 2, 3};
    ucc_team_t *teamA  = alloc_stub_team();
    ASSERT_NE(nullptr, teamA);
    ucc_team_params_t pA = make_array_id_params(arr, 3, 0, 7);
    ASSERT_EQ(
        UCC_OK, ucc_team_cache_identity_build(&pA, &teamA->cache_identity));

    ucc_spin_lock(&cache->lock);
    ASSERT_EQ(UCC_OK, insert_dormant(cache, teamA));
    ucc_spin_unlock(&cache->lock);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, teamA->cache_state);

    /* Same membership, DIFFERENT external id -> same hash, different ext_id. */
    ucc_team_cache_identity_t keyB;
    build_id_key(arr, 3, 0, 8, keyB);

    ASSERT_EQ(teamA->cache_identity.hash, keyB.hash);
    ASSERT_NE(teamA->cache_identity.ext_id, keyB.ext_id);

    ucc_spin_lock(&cache->lock);
    ucc_team_t *found = ucc_team_cache_lookup(cache, &keyB);
    ucc_spin_unlock(&cache->lock);

    EXPECT_EQ(nullptr, found)
        << "trust-hash mode must still reject a differing ext_id";
    EXPECT_EQ(1u, cache->stats.misses);
    EXPECT_EQ(0u, cache->stats.hits);

    ucc_team_cache_identity_free(&keyB);
    erase_and_free(cache, {teamA});
}

/* All counters start zeroed; insert/hit/miss/hit-after-put accumulate them as
   expected.  Also folds the insert->DORMANT + size==1 postcondition. */
UCC_TEST_F(test_team_cache, stats_accumulate_correctly)
{
    ScopedCache cache(16, 0);

    EXPECT_EQ(0u, cache->stats.lookups);
    EXPECT_EQ(0u, cache->stats.hits);
    EXPECT_EQ(0u, cache->stats.misses);
    EXPECT_EQ(0u, cache->stats.inserts);

    ucc_rank_t        arr1[2] = {0, 1};
    ucc_rank_t        arr2[3] = {0, 1, 2};
    ucc_team_params_t p1      = make_array_params(arr1, 2, 0);
    ucc_team_params_t p2      = make_array_params(arr2, 3, 0);

    ucc_team_t       *t1      = alloc_stub_team();
    ucc_team_t       *t2      = alloc_stub_team();
    ASSERT_NE(nullptr, t1);
    ASSERT_NE(nullptr, t2);

    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p1, &t1->cache_identity));
    ASSERT_EQ(UCC_OK, ucc_team_cache_identity_build(&p2, &t2->cache_identity));

    ucc_team_cache_identity_t k1, k2;
    build_identity(p1, k1);
    build_identity(p2, k2);

    ucc_spin_lock(&cache->lock);

    /* Insert t1: DORMANT, size 1, one insert, no lookup counted. */
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t1));
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, t1->cache_state);
    EXPECT_EQ(1u, cache->size);
    EXPECT_EQ(1u, cache->stats.inserts);
    EXPECT_EQ(0u, cache->stats.lookups);

    /* Lookup t1 (hit). */
    EXPECT_EQ(t1, ucc_team_cache_lookup(cache, &k1));
    EXPECT_EQ(1u, cache->stats.lookups);
    EXPECT_EQ(1u, cache->stats.hits);
    EXPECT_EQ(0u, cache->stats.misses);

    /* Lookup t2 identity (miss, not inserted). */
    EXPECT_EQ(nullptr, ucc_team_cache_lookup(cache, &k2));
    EXPECT_EQ(2u, cache->stats.lookups);
    EXPECT_EQ(1u, cache->stats.hits);
    EXPECT_EQ(1u, cache->stats.misses);

    /* Insert t2. */
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t2));
    EXPECT_EQ(2u, cache->stats.inserts);

    /* Lookup t1 again (another hit). */
    EXPECT_EQ(t1, ucc_team_cache_lookup(cache, &k1));
    EXPECT_EQ(3u, cache->stats.lookups);
    EXPECT_EQ(2u, cache->stats.hits);
    EXPECT_EQ(1u, cache->stats.misses);

    ucc_spin_unlock(&cache->lock);

    ucc_team_cache_identity_free(&k1);
    ucc_team_cache_identity_free(&k2);
    erase_and_free(cache, {t1, t2});
}

/* dump_stats executes without fault (indirectly validates the format string),
   including the zero-lookups divide-by-zero guard and the NULL no-op. */
UCC_TEST_F(test_team_cache, dump_stats_no_crash)
{
    ScopedCache cache(16, 0);

    ucc_spin_lock(&cache->lock);
    cache->stats.lookups = 100;
    cache->stats.hits    = 80;
    cache->stats.misses  = 20;
    cache->stats.inserts = 50;
    ucc_spin_unlock(&cache->lock);
    ucc_team_cache_dump_stats(cache);

    ucc_spin_lock(&cache->lock);
    cache->stats.lookups = 0;
    ucc_spin_unlock(&cache->lock);
    ucc_team_cache_dump_stats(cache);

    ucc_team_cache_dump_stats(nullptr);
}

/* Chained-bucket invariants (stub teams + identity injection). */

/* Allocate a stub team with @arr membership and external id @ext_id. */
static ucc_team_t *alloc_stub_team_with_id(
    ucc_rank_t *arr, ucc_rank_t n, ucc_rank_t self_ep, uint64_t ext_id)
{
    ucc_team_params_t p = make_array_id_params(arr, n, self_ep, ext_id);

    ucc_team_t       *t = alloc_stub_team();
    if (!t) {
        return nullptr;
    }
    if (UCC_OK != ucc_team_cache_identity_build(&p, &t->cache_identity)) {
        ucc_free(t);
        return nullptr;
    }
    return t;
}

/* Same membership, different ext_ids chain in one membership-only bucket: each
   insert increments size (not de-duped), full-identity lookup finds each by
   ext_id, and head + sibling erase collapse the chain and drop size correctly. */
UCC_TEST_F(test_team_cache, chained_bucket_same_membership_different_ext_id)
{
    ScopedCache cache(16, 0);

    ucc_rank_t  arr[3] = {1, 2, 3};

    ucc_team_t *t10    = alloc_stub_team_with_id(arr, 3, 0, 10);
    ucc_team_t *t20    = alloc_stub_team_with_id(arr, 3, 0, 20);
    ucc_team_t *t30    = alloc_stub_team_with_id(arr, 3, 0, 30);
    ASSERT_NE(nullptr, t10);
    ASSERT_NE(nullptr, t20);
    ASSERT_NE(nullptr, t30);

    ASSERT_EQ(t10->cache_identity.hash, t20->cache_identity.hash);
    ASSERT_EQ(t10->cache_identity.hash, t30->cache_identity.hash);
    ASSERT_NE(t10->cache_identity.ext_id, t20->cache_identity.ext_id);
    ASSERT_NE(t10->cache_identity.ext_id, t30->cache_identity.ext_id);

    ucc_spin_lock(&cache->lock);

    EXPECT_EQ(UCC_OK, insert_dormant(cache, t10));
    EXPECT_EQ(1u, cache->size);
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t20));
    EXPECT_EQ(2u, cache->size);
    EXPECT_EQ(UCC_OK, insert_dormant(cache, t30));
    EXPECT_EQ(3u, cache->size);

    ucc_team_cache_identity_t key10, key20, key30;
    build_id_key(arr, 3, 0, 10, key10);
    build_id_key(arr, 3, 0, 20, key20);
    build_id_key(arr, 3, 0, 30, key30);

    /* Each is independently reachable, and repeated lookups are side-effect
       free. */
    EXPECT_EQ(t10, ucc_team_cache_lookup(cache, &key10));
    EXPECT_EQ(t20, ucc_team_cache_lookup(cache, &key20));
    EXPECT_EQ(t30, ucc_team_cache_lookup(cache, &key30));
    EXPECT_EQ(t10, ucc_team_cache_lookup(cache, &key10));
    EXPECT_EQ(t30, ucc_team_cache_lookup(cache, &key30));

    /* Erase the chain head (t10): t20 is promoted; size drops by one. */
    ucc_team_cache_table_erase(cache, t10);
    EXPECT_EQ(2u, cache->size);
    EXPECT_EQ(nullptr, ucc_team_cache_lookup(cache, &key10));
    EXPECT_EQ(t20, ucc_team_cache_lookup(cache, &key20));
    EXPECT_EQ(t30, ucc_team_cache_lookup(cache, &key30));

    /* Erase a non-head sibling (t30). */
    ucc_team_cache_table_erase(cache, t30);
    EXPECT_EQ(1u, cache->size);
    EXPECT_EQ(nullptr, ucc_team_cache_lookup(cache, &key30));
    EXPECT_EQ(t20, ucc_team_cache_lookup(cache, &key20));

    /* Erase the last entry (t20): bucket removed. */
    ucc_team_cache_table_erase(cache, t20);
    EXPECT_EQ(0u, cache->size);
    EXPECT_EQ(nullptr, ucc_team_cache_lookup(cache, &key20));

    ucc_team_cache_set_state(cache, t10, UCC_TEAM_CACHE_STATE_NONE);
    ucc_team_cache_set_state(cache, t20, UCC_TEAM_CACHE_STATE_NONE);
    ucc_team_cache_set_state(cache, t30, UCC_TEAM_CACHE_STATE_NONE);
    ucc_spin_unlock(&cache->lock);

    ucc_team_cache_identity_free(&key10);
    ucc_team_cache_identity_free(&key20);
    ucc_team_cache_identity_free(&key30);
    free_stub_team(t10);
    free_stub_team(t20);
    free_stub_team(t30);
}

/* Cache-concurrency stress: overlapping create_post on the same context is
   invalid; cache->lock guards a destroy that overlaps a create from another
   thread. These tests drive the locked cache API directly from std::threads. */
static bool cache_concurrency_runnable(void)
{
    unsigned hw = std::thread::hardware_concurrency();
    return (hw == 0) || (hw >= 2);
}

/* Build @n stub teams with pairwise-distinct membership */
static void build_distinct_stub_teams(
    std::vector<ucc_team_t *>            &teams,
    std::vector<std::vector<ucc_rank_t>> &members, int n, int size_mod)
{
    for (int i = 0; i < n; i++) {
        int sz = 2 + (i % size_mod);
        members[i].resize(sz);
        for (int j = 0; j < sz; j++) {
            members[i][j] = (ucc_rank_t)j;
        }
        ucc_team_params_t p = make_array_params(
            members[i].data(), (ucc_rank_t)sz, 0);

        teams[i] = alloc_stub_team();
        ASSERT_NE(nullptr, teams[i]);
        ASSERT_EQ(
            UCC_OK,
            ucc_team_cache_identity_build(&p, &teams[i]->cache_identity));
    }
}

/* Erase each resident stub under the lock and free it - concurrency teardown. */
static void drain_stub_teams(
    ucc_team_cache_t *cache, std::vector<ucc_team_t *> &teams)
{
    for (auto *t : teams) {
        ucc_spin_lock(&cache->lock);
        erase_stub(cache, t);
        ucc_spin_unlock(&cache->lock);
        free_stub_team(t);
    }
}

/* lookup_live skips DORMANT teams and returns the LIVE same-membership sibling,
   which is the parent a derived create borrows its artifacts from. */
UCC_TEST_F(test_team_cache, lookup_live_returns_live_sibling)
{
    ScopedCache cache(16, 0);

    ucc_rank_t  arr[3]    = {10, 20, 30};

    ucc_team_t *t_dormant = alloc_stub_team_with_id(arr, 3, 0, 10);
    ucc_team_t *t_live    = alloc_stub_team_with_id(arr, 3, 0, 20);
    ASSERT_NE(nullptr, t_dormant);
    ASSERT_NE(nullptr, t_live);
    ASSERT_EQ(t_dormant->cache_identity.hash, t_live->cache_identity.hash);

    ucc_spin_lock(&cache->lock);

    ASSERT_EQ(UCC_OK, insert_dormant(cache, t_dormant));
    ASSERT_EQ(UCC_OK, insert_dormant(cache, t_live));
    EXPECT_EQ(2u, cache->size);

    ucc_team_cache_set_state(cache, t_live, UCC_TEAM_CACHE_STATE_LIVE);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, t_live->cache_state);

    ucc_team_cache_identity_t key;
    build_id_key(arr, 3, 0, 10, key);

    /* Full-identity lookup returns the DORMANT team; lookup_live returns the
       LIVE sibling, skipping the dormant one. */
    EXPECT_EQ(t_dormant, ucc_team_cache_lookup(cache, &key));
    EXPECT_EQ(t_live, ucc_team_cache_lookup_live(cache, &key));

    /* Release the live sibling to dormant: no live sibling, so NULL. */
    ucc_team_cache_set_state(cache, t_live, UCC_TEAM_CACHE_STATE_DORMANT);
    EXPECT_EQ(nullptr, ucc_team_cache_lookup_live(cache, &key));

    erase_stub(cache, t_dormant);
    erase_stub(cache, t_live);
    ucc_spin_unlock(&cache->lock);

    ucc_team_cache_identity_free(&key);
    free_stub_team(t_dormant);
    free_stub_team(t_live);
}

/* Contended DESTROY + LOOKUP path.  A pool of DORMANT stub teams; N threads
   race, each iteration under cache->lock: lookup, adopt on a DORMANT hit, then
   release. */
UCC_TEST_F(test_team_cache, concurrent_lookup_adopt_release_stress)
{
    if (!cache_concurrency_runnable()) {
        GTEST_SKIP() << "host lacks >= 2 concurrent threads for cache stress";
    }

    const int n_iters   = 500;
    const int n_threads = 8;
    const int n_teams   = 16;

    ScopedCache cache(64, 0);

    std::vector<ucc_team_t *>              teams(n_teams);
    std::vector<ucc_team_cache_identity_t> keys(n_teams);
    std::vector<std::vector<ucc_rank_t>>   members(n_teams);
    std::vector<std::atomic<bool>>         owned(n_teams);

    build_distinct_stub_teams(teams, members, n_teams, /*size_mod=*/n_teams);
    for (int i = 0; i < n_teams; i++) {
        ucc_spin_lock(&cache->lock);
        ASSERT_EQ(UCC_OK, insert_dormant(cache, teams[i]));
        ucc_spin_unlock(&cache->lock);
        ASSERT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, teams[i]->cache_state);

        ucc_team_params_t p = make_array_params(
            members[i].data(), (ucc_rank_t)members[i].size(), 0);
        build_identity(p, keys[i]);
        owned[i].store(false);
    }

    const uint32_t    size_before = cache->size;

    std::atomic<bool> double_adopt{false};
    std::atomic<bool> bad_state{false};

    auto              worker = [&](int seed) {
        std::mt19937 rng((unsigned)(seed * 2654435761u + 1));
        for (int it = 0; it < n_iters; it++) {
            int idx = rng() % n_teams;

            /* Adopt phase: lookup and DORMANT -> LIVE under one lock */
            ucc_spin_lock(&cache->lock);
            ucc_team_t *t = ucc_team_cache_lookup(cache, &keys[idx]);
            if (t != nullptr) {
                if (t->cache_state != UCC_TEAM_CACHE_STATE_DORMANT) {
                    bad_state.store(true);
                }
                ucc_team_cache_set_state(cache, t, UCC_TEAM_CACHE_STATE_LIVE);
            }
            ucc_spin_unlock(&cache->lock);

            if (t == nullptr) {
                continue; /* another thread holds it live: legal miss */
            }

            /* Only one thread may hold this team live at a time. */
            if (owned[idx].exchange(true)) {
                double_adopt.store(true);
            }
            std::this_thread::yield();
            owned[idx].store(false);

            /* Release phase: LIVE -> DORMANT */
            ucc_spin_lock(&cache->lock);
            if (t->cache_state != UCC_TEAM_CACHE_STATE_LIVE) {
                bad_state.store(true);
            }
            ucc_team_cache_set_state(cache, t, UCC_TEAM_CACHE_STATE_DORMANT);
            ucc_spin_unlock(&cache->lock);
        }
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < n_threads; i++) {
        pool.emplace_back(worker, i);
    }
    for (auto &th : pool) {
        th.join();
    }

    EXPECT_FALSE(double_adopt.load())
        << "a LIVE team was adopted by two threads concurrently";
    EXPECT_FALSE(bad_state.load())
        << "cache state invariant violated under concurrency";

    EXPECT_EQ(size_before, cache->size);
    for (int i = 0; i < n_teams; i++) {
        EXPECT_EQ(UCC_TEAM_CACHE_STATE_DORMANT, teams[i]->cache_state)
            << "team " << i << " must settle back to DORMANT";
    }

    for (int i = 0; i < n_teams; i++) {
        ucc_team_cache_identity_free(&keys[i]);
    }
    drain_stub_teams(cache, teams);
}

/* Integration tests: full create->use->destroy->recreate cycle through
   UccJob/UccTeam (real create_post / create_test / destroy).  White-box access
   to ucc_team_t.cache_state and ucc_context_t.team_cache asserts dormant-reuse
   invariants.  Caching is enabled per-test via the UccJob env-var mechanism. */
class test_team_cache_integration : public ucc::test {};

/* Return the underlying ucc_team_t* from a per-process team handle. */
static ucc_team_t *team_ptr(UccTeam_h &team, int proc_idx = 0)
{
    return (ucc_team_t *)team->procs[proc_idx].team;
}

/* Return the ucc_context_t* for the given process in a team. */
static ucc_context_t *ctx_ptr(UccTeam_h &team, int proc_idx = 0)
{
    return (ucc_context_t *)team->procs[proc_idx].p.get()->ctx_h;
}

/* True if the team that lived at @handle is on @ctx's dormant list. @handle is
   compared by value only: when a destroy does NOT admit the team to the cache
   the object is freed, so reading handle->cache_state would be a use-after-free
   in exactly the case a dormancy assertion exists to catch. */
static bool is_dormant(ucc_context_t *ctx, const ucc_team_t *handle)
{
    ucc_team_t *dt;

    ucc_list_for_each (dt, &ctx->team_cache->dormant, cache_link) {
        if (dt == handle) {
            return true;
        }
    }
    return false;
}

/* A team of the first @n_procs processes with the requested id @id, which
   makes it cacheable. */
static UccTeam_h id_team(UccJob &job, int n_procs, uint64_t id,
                         bool is_onesided = false)
{
    return job.create_team(n_procs, true, true, is_onesided, (int64_t)id);
}

/* Run a single barrier collective on a team and assert it completes. */
static void run_barrier(UccTeam_h &team)
{
    ucc_coll_args_t coll;
    coll.mask      = 0;
    coll.coll_type = UCC_COLL_TYPE_BARRIER;
    UccReq req(team, &coll);
    req.start();
    ASSERT_EQ(UCC_OK, req.wait());
}

/* Re-adopt a dormant team of @n_procs members twice, with traffic each time */
static void dormant_reuse_n(int n_procs)
{
    UccJob job(
        8,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});
    UccTeam_h                    t = id_team(job, n_procs, n_procs);
    std::vector<ucc_team_t *>    tp;
    std::vector<ucc_context_t *> ctx;
    int                          i, cycle;

    for (i = 0; i < n_procs; i++) {
        tp.push_back(team_ptr(t, i));
        ctx.push_back(ctx_ptr(t, i));
    }
    run_barrier(t);

    for (cycle = 0; cycle < 2; cycle++) {
        t.reset();
        for (i = 0; i < n_procs; i++) {
            ASSERT_TRUE(is_dormant(ctx[i], tp[i])) << "proc " << i;
        }
        t = id_team(job, n_procs, n_procs);
        for (i = 0; i < n_procs; i++) {
            ASSERT_EQ(tp[i], team_ptr(t, i)) << "proc " << i;
            ASSERT_EQ(UCC_TEAM_CACHE_STATE_LIVE, tp[i]->cache_state);
        }
        run_barrier(t);
    }
}

UCC_TEST_F(test_team_cache_integration, dormant_reuse_4proc)
{
    dormant_reuse_n(4);
}

UCC_TEST_F(test_team_cache_integration, dormant_reuse_8proc)
{
    dormant_reuse_n(8);
}

/* A create with other team flags does not take the dormant team */
UCC_TEST_F(test_team_cache_integration, other_flags_no_reuse)
{
    UccJob job(
        3,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});
    UccTeam_h      t1   = id_team(job, 2, 2, /*is_onesided=*/true);
    ucc_team_t    *tp0  = team_ptr(t1, 0);
    ucc_context_t *ctx0 = ctx_ptr(t1, 0);

    t1.reset();
    ASSERT_TRUE(is_dormant(ctx0, tp0));

    UccTeam_h t2 = id_team(job, 2, 2, /*is_onesided=*/false);
    EXPECT_NE(tp0, team_ptr(t2, 0));
    EXPECT_TRUE(is_dormant(ctx0, tp0));
    run_barrier(t2);
    t2.reset();

    UccTeam_h t3 = id_team(job, 2, 2, /*is_onesided=*/true);
    EXPECT_EQ(tp0, team_ptr(t3, 0));
    run_barrier(t3);
}

/* create->barrier->destroy->recreate-identical must re-adopt the SAME
   ucc_team_t (pointer + team-id preserved) and record a hit on the second
   create, then drive a second lifetime cycle. */
UCC_TEST_F(test_team_cache_integration, dormant_reuse)
{
    UccJob job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});

    UccTeam_h   t1         = id_team(job, 2, 2);

    ucc_team_t *tp0_before = team_ptr(t1, 0);
    ucc_team_t *tp1_before = team_ptr(t1, 1);
    uint16_t    id0_before = tp0_before->id;

    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, tp0_before->cache_state);

    /* Both contexts are captured before the reset below drops the team. */
    ucc_context_t *ctx0 = ctx_ptr(t1, 0);
    ucc_context_t *ctx1 = ctx_ptr(t1, 1);
    ASSERT_NE(nullptr, ctx0->team_cache);

    /* First create: a miss, no hit, one insert. */
    EXPECT_GE(ctx0->team_cache->stats.lookups, 1u);
    EXPECT_EQ(0u, ctx0->team_cache->stats.hits);
    EXPECT_EQ(1u, ctx0->team_cache->stats.inserts);

    run_barrier(t1);

    t1.reset();
    EXPECT_TRUE(is_dormant(ctx0, tp0_before));
    EXPECT_TRUE(is_dormant(ctx1, tp1_before));

    /* Second team, IDENTICAL membership -> re-adopt the dormant team. */
    UccTeam_h   t2        = id_team(job, 2, 2);

    ucc_team_t *tp0_after = team_ptr(t2, 0);
    ucc_team_t *tp1_after = team_ptr(t2, 1);

    EXPECT_EQ(tp0_before, tp0_after) << "team not reused";
    EXPECT_EQ(tp1_before, tp1_after) << "team not reused";
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, tp0_after->cache_state);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, tp1_after->cache_state);
    EXPECT_EQ(id0_before, tp0_after->id)
        << "re-adopted team must retain its original team ID";

    /* Second create: one more lookup, exactly one hit, no extra insert. */
    EXPECT_GE(ctx0->team_cache->stats.lookups, 2u);
    EXPECT_EQ(1u, ctx0->team_cache->stats.hits);
    EXPECT_EQ(1u, ctx0->team_cache->stats.inserts);

    run_barrier(t2);

    t2.reset();
    EXPECT_TRUE(is_dormant(ctx0, tp0_after));
}

static ucc_status_t destroy_team_blocking(ucc_context_t *ctx, ucc_team_h team)
{
    ucc_status_t status;

    while (UCC_INPROGRESS == (status = ucc_team_destroy(team))) {
        ucc_context_progress(ctx);
    }
    return status;
}

/* True if pool id @id is free on @ctx */
static bool pool_id_is_free(ucc_context_t *ctx, uint16_t id)
{
    return (ctx->ids.pool[(id - 1) / 64] & ((uint64_t)1 << ((id - 1) % 64))) != 0;
}

/* With UCC_TEAM_CACHE_ENABLE=n, create->destroy->recreate produces DISTINCT
   ucc_team_t pointers. */
UCC_TEST_F(test_team_cache_integration, knob_off)
{
    UccJob job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "n")});

    UccTeam_h      t1        = job.create_team(2, /*use_team_ep_map=*/true);
    ucc_team_t    *tp_before = team_ptr(t1, 0);

    ucc_context_t *ctx0      = ctx_ptr(t1, 0);
    EXPECT_EQ(nullptr, ctx0->team_cache)
        << "team_cache must be NULL when caching is disabled";

    run_barrier(t1);

    /* Create t2 while t1 is still live so pointer-distinctness is meaningful. */
    UccTeam_h   t2       = job.create_team(2, /*use_team_ep_map=*/true);
    ucc_team_t *tp_after = team_ptr(t2, 0);

    EXPECT_NE(tp_before, tp_after);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, tp_after->cache_state);

    run_barrier(t2);
    t1.reset();
}

/* Cache on, no EP_MAP: the create does not take the cache, as
   ucc_team_cache_identity_build rejects it, and the team is never retained. */
UCC_TEST_F(test_team_cache_integration, no_ep_map_stays_uncached)
{
    UccJob job(
        3,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});
    UccTeam_h         n1    = job.create_team(2, /*use_team_ep_map=*/false);
    ucc_team_cache_t *cache = ctx_ptr(n1, 0)->team_cache;

    ASSERT_NE(nullptr, cache);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, team_ptr(n1, 0)->cache_state);
    EXPECT_EQ(0u, cache->size);
    EXPECT_EQ(0u, cache->stats.lookups);
    EXPECT_EQ(0u, cache->stats.inserts);
    run_barrier(n1);
    n1.reset();
    EXPECT_TRUE(ucc_list_is_empty(&cache->dormant));

    UccTeam_h n2 = job.create_team(2, /*use_team_ep_map=*/false);
    run_barrier(n2);
}

/* With DISABLE_LINEAR_CHECK=y the hash-trust path is used; for non-colliding
   membership it produces the same dormant reuse as the safe path. */
UCC_TEST_F(test_team_cache_integration, disable_linear_check_accepted)
{
    UccJob job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y"),
         ucc_env_var_t("UCC_TEAM_CACHE_DISABLE_LINEAR_CHECK", "y")});

    UccTeam_h t1 = id_team(job, 2, 2);
    ASSERT_NE(nullptr, t1);

    ucc_team_t    *tp0_before = team_ptr(t1, 0);
    ucc_context_t *ctx0       = ctx_ptr(t1, 0);

    ASSERT_NE(nullptr, ctx0->team_cache);
    EXPECT_NE(0u, ctx0->team_cache->disable_linear_check);

    run_barrier(t1);
    t1.reset();
    EXPECT_TRUE(is_dormant(ctx0, tp0_before));

    UccTeam_h t2 = id_team(job, 2, 2);
    ASSERT_NE(nullptr, t2);

    ucc_team_t *tp0_after = team_ptr(t2, 0);
    EXPECT_EQ(tp0_before, tp0_after)
        << "hash-trust re-adopt must return the same ucc_team_t pointer";
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, tp0_after->cache_state);
    EXPECT_GE(ctx0->team_cache->stats.hits, 1u);

    run_barrier(t2);
}

/* Two simultaneously-LIVE identical-membership teams (parent + derived) with
   distinct team-ids run interleaved-order collectives.  A shared id would
   cross-match in the (team_id, src_rank, seq_num) tag space and produce a wrong
   result or hang; the derived team's own id keeps the streams isolated. */

/* One in-flight per-proc collective: request + owned buffers + expected. */
struct coll_op {
    ucc_coll_req_h req;
    ucc_context_h  ctx;
    int64_t        sbuf;
    int64_t        rbuf;
    int64_t        expect;
    bool           is_allreduce;
};

static void set_int64_host_buf(ucc_coll_buffer_info_t &info, int64_t *buf)
{
    info.buffer   = buf;
    info.count    = 1;
    info.datatype = UCC_DT_INT64;
    info.mem_type = UCC_MEMORY_TYPE_HOST;
}

/* init + post @args as @op's request on proc @p of @team. */
static void post_op(UccTeam_h &team, int p, ucc_coll_args_t &args, coll_op &op)
{
    op.ctx = ctx_ptr(team, p);
    ASSERT_EQ(UCC_OK, ucc_collective_init(&args, &op.req, team->procs[p].team));
    ASSERT_EQ(UCC_OK, ucc_collective_post(op.req));
}

/* Post an allreduce(SUM) of one int64 on proc @p; result must equal @expect. */
static void post_allreduce(
    UccTeam_h &team, int p, int64_t val, int64_t expect, coll_op &op)
{
    op.sbuf         = val;
    op.rbuf         = 0;
    op.expect       = expect;
    op.is_allreduce = true;

    ucc_coll_args_t args;
    memset(&args, 0, sizeof(args));
    args.coll_type = UCC_COLL_TYPE_ALLREDUCE;
    args.op        = UCC_OP_SUM;
    set_int64_host_buf(args.src.info, &op.sbuf);
    set_int64_host_buf(args.dst.info, &op.rbuf);

    post_op(team, p, args, op);
}

/* Post a bcast of a single int64 from root proc 0 on proc @p. */
static void post_bcast(UccTeam_h &team, int p, int64_t val, coll_op &op)
{
    op.rbuf         = (p == 0) ? val : 0;
    op.expect       = val;
    op.is_allreduce = false;

    ucc_coll_args_t args;
    memset(&args, 0, sizeof(args));
    args.coll_type = UCC_COLL_TYPE_BCAST;
    args.root      = 0;
    set_int64_host_buf(args.src.info, &op.rbuf);

    post_op(team, p, args, op);
}

/* Drive a set of in-flight per-proc collectives to completion, finalize, and
   validate each.  Every participating context is pumped each round. */
static void drive_and_check(std::vector<coll_op *> ops)
{
    bool all_done = false;
    while (!all_done) {
        all_done = true;
        for (auto *op : ops) {
            ucc_status_t st = ucc_collective_test(op->req);
            ASSERT_GE(st, 0);
            if (st != UCC_OK) {
                all_done = false;
            }
        }
        for (auto *op : ops) {
            ucc_context_progress(op->ctx);
        }
    }
    for (auto *op : ops) {
        ASSERT_EQ(UCC_OK, ucc_collective_finalize(op->req));
        ASSERT_EQ(op->expect, op->rbuf)
            << (op->is_allreduce ? "allreduce" : "bcast") << " wrong result";
    }
}

/* Parent (LIVE) + derived team, identical 2-proc membership, distinct team-ids.
   Each rank posts on each team in OPPOSITE relative order; distinct tag domains
   keep this correct where a shared id would cross-match. */
UCC_TEST_F(test_team_cache_integration, derived_coexist_interleaved)
{
    UccJob job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});

    UccTeam_h   t1 = id_team(job, 2, 2);

    ucc_team_t *p0 = team_ptr(t1, 0);
    ucc_team_t *p1 = team_ptr(t1, 1);
    ASSERT_EQ(UCC_TEAM_CACHE_STATE_LIVE, p0->cache_state);
    EXPECT_EQ(0, p0->is_derived);
    ASSERT_NE(nullptr, p0->artifacts);
    run_barrier(t1);

    UccTeam_h   t2 = id_team(job, 2, 3);

    ucc_team_t *d0 = team_ptr(t2, 0);
    ucc_team_t *d1 = team_ptr(t2, 1);

    /* Derivation fired: distinct object per proc, is_derived, cached under its
       own id, sharing the parent's artifacts holder. */
    ASSERT_EQ(1, d0->is_derived);
    EXPECT_EQ(1, d1->is_derived);
    EXPECT_NE(p0, d0);
    EXPECT_NE(p1, d1);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, d0->cache_state);
    EXPECT_EQ(p0->artifacts, d0->artifacts);
    EXPECT_EQ(p1->artifacts, d1->artifacts);
    EXPECT_GE(d0->artifacts->refcount, 2);

    /* Distinct team-ids => distinct tag/seq domains.  ASSERT so a shared id
       fails fast instead of hanging the loop below. */
    ASSERT_NE(p0->id, d0->id);
    ASSERT_NE(team_ptr(t1, 1)->id, team_ptr(t2, 1)->id);

    const int kIters = 40;
    for (int it = 0; it < kIters; it++) {
        int64_t ar_val = 100 + it;
        int64_t ar_exp = ar_val * 2;
        int64_t bc_val = 900000 + it;

        coll_op p0_ar, p0_bc, p1_ar, p1_bc;

        /* proc 0: t1.allreduce then t2.bcast; proc 1: opposite order. */
        post_allreduce(t1, 0, ar_val, ar_exp, p0_ar);
        post_bcast(t2, 0, bc_val, p0_bc);
        post_bcast(t2, 1, bc_val, p1_bc);
        post_allreduce(t1, 1, ar_val, ar_exp, p1_ar);

        drive_and_check({&p0_ar, &p1_ar, &p0_bc, &p1_bc});
    }

    /* Teardown: derived first, parent last.  Parent must remain LIVE + usable. */
    t2.reset();
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, p0->cache_state);
    run_barrier(t1);
    t1.reset();
}

/* CL/HIER with the cache: a derived team, then dormant reuse of its parent */
UCC_TEST_F(test_team_cache_integration, hier_dormant_and_derived)
{
    UccJob job(
        16,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y"),
         ucc_env_var_t("UCC_CLS", "basic,hier")});
    UccTeam_h      t1   = id_team(job, 16, 16);
    ucc_team_t    *tp0  = team_ptr(t1, 0);
    ucc_context_t *ctx0 = ctx_ptr(t1, 0);
    bool           hier = false;
    int            i;

    ASSERT_NE(nullptr, ctx0->team_cache);
    for (i = 0; i < tp0->n_cl_teams; i++) {
        if (0 == strcmp("hier",
                        UCC_CL_TEAM_IFACE(tp0->cl_teams[i])->super.name)) {
            hier = true;
        }
    }
    ASSERT_TRUE(hier) << "the team has no CL/HIER team";

    UccTeam_h t2 = id_team(job, 16, 17);
    EXPECT_NE(0, team_ptr(t2, 0)->is_derived);
    EXPECT_EQ(tp0->artifacts, team_ptr(t2, 0)->artifacts);
    run_barrier(t2);
    run_barrier(t1);

    /* The destroy of the cached parent is what asks CL/HIER for its caps */
    t2.reset();
    t1.reset();
    EXPECT_TRUE(is_dormant(ctx0, tp0));

    UccTeam_h t3 = id_team(job, 16, 16);
    EXPECT_EQ(tp0, team_ptr(t3, 0));
    run_barrier(t3);
}

/* A team with an outstanding persistent handle (persistent_coll_count > 0) must
   NOT enter DORMANT state at destroy time. The cache guard bypasses admission so
   a stale handle cannot corrupt a later re-adopted communicator. Verify by
   checking that the dormant list is empty after destroy. */
UCC_TEST_F(test_team_cache_integration, persistent_handle_blocks_dormant_admission)
{
    UccJob job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});

    UccTeam_h      t1   = id_team(job, 2, 2);
    ucc_context_t *ctx0 = ctx_ptr(t1, 0);
    ASSERT_NE(nullptr, ctx0->team_cache);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, team_ptr(t1, 0)->cache_state);

    run_barrier(t1);

    /* Simulate outstanding persistent handles on every rank's team by
       manually bumping persistent_coll_count. In production this counter is
       incremented by ucc_collective_init for each persistent collective. */
    for (int i = 0; i < 2; i++) {
        team_ptr(t1, i)->persistent_coll_count = 1;
    }

    /* Destroy the team. The persistent_coll_count guard must fire on every
       rank and bypass the DORMANT transition, so the team is torn down
       immediately rather than retained in the cache. The dormant list must
       be empty; the team pointer is freed and must not be dereferenced. */
    t1.reset();
    EXPECT_TRUE(ucc_list_is_empty(&ctx0->team_cache->dormant))
        << "team with persistent_coll_count > 0 must not enter dormant cache";
}

static ucc_status_t tl_team_refuses_cache(const ucc_base_team_t *team,
                                          ucc_base_team_attr_t  *attr)
{
    attr->cache_caps = (ucc_base_team_cache_cap_t)0;
    return UCC_OK;
}

/* A TL team that does not let the cache keep it: the team is torn down */
UCC_TEST_F(test_team_cache_integration, tl_refusal_blocks_dormancy)
{
    ScopedEnv cls_guard("UCC_CLS");
    ScopedEnv tls_guard("UCC_CL_BASIC_TLS");
    UccJob    job(
        3,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y"),
         ucc_env_var_t("UCC_CLS", "basic"),
         ucc_env_var_t("UCC_CL_BASIC_TLS", "ucp")});
    UccTeam_h         t1     = id_team(job, 2, 2);
    ucc_team_t       *tp[2]  = {team_ptr(t1, 0), team_ptr(t1, 1)};
    ucc_context_t    *ctx[2] = {ctx_ptr(t1, 0), ctx_ptr(t1, 1)};
    ucc_team_cache_t *cache  = ctx[0]->team_cache;
    ucc_tl_team_t    *tl     = ucc_derived_of(tp[0]->cl_teams[0],
                                              ucc_cl_basic_team_t)->tl_teams[0];
    ucc_tl_iface_t   *tl_iface = UCC_TL_TEAM_IFACE(tl);
    ucc_status_t (*real_get_attr)(const ucc_base_team_t *,
                                  ucc_base_team_attr_t *);

    ASSERT_NE(nullptr, cache);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, tp[0]->cache_state);
    EXPECT_NE(0, ucc_team_cache_caps(tp[0]) & UCC_TEAM_CACHE_CAP_DORMANT);
    run_barrier(t1);
    real_get_attr           = tl_iface->team.get_attr;
    tl_iface->team.get_attr = tl_team_refuses_cache;
    EXPECT_EQ(0, ucc_team_cache_caps(tp[0]) & UCC_TEAM_CACHE_CAP_DORMANT);
    t1.reset();
    tl_iface->team.get_attr = real_get_attr;

    EXPECT_FALSE(is_dormant(ctx[0], tp[0]));
    EXPECT_FALSE(is_dormant(ctx[1], tp[1]));
    EXPECT_EQ(0u, cache->size);

    /* Every member builds the team again */
    UccTeam_h t2 = id_team(job, 2, 2);
    EXPECT_EQ(0u, cache->stats.hits);
    EXPECT_EQ(2u, cache->stats.inserts);
    run_barrier(t2);
}

/* An id freed while this rank waits in an id allocation must stay free */
UCC_TEST_F(test_team_cache_integration, id_released_during_id_alloc)
{
    UccJob         job(3, UccJob::UCC_JOB_CTX_GLOBAL);
    ucc_context_t *ctx[2]     = {(ucc_context_t *)job.procs[0]->ctx_h,
                                 (ucc_context_t *)job.procs[1]->ctx_h};
    ucc_rank_t     members[2] = {0, 1};
    ucc_team_h     old_h[2]   = {NULL, NULL};
    ucc_team_h     new_h[2]   = {NULL, NULL};
    ucc_status_t   status[2];
    uint16_t       old_id     = 0;
    int            i, k, round;

    for (round = 0; round < 2; round++) {
        ucc_team_h *handle = (round == 0) ? old_h : new_h;

        for (i = 0; i < 2; i++) {
            ucc_team_params_t params = make_array_params(members, 2, i);
            ucc_context_h     ctx_h  = ctx[i];

            params.mask    |= UCC_TEAM_PARAM_FIELD_EP_RANGE;
            params.ep_range = UCC_COLLECTIVE_EP_RANGE_CONTIG;
            ASSERT_EQ(UCC_OK,
                      ucc_team_create_post(&ctx_h, 1, &params, &handle[i]));
        }
        if (round == 1) {
            /* Rank 1 does not answer yet: rank 0 waits in the id allreduce */
            for (k = 0; k < 100; k++) {
                ucc_context_progress(ctx[0]);
                ASSERT_EQ(UCC_INPROGRESS, ucc_team_create_test(new_h[0]));
            }
            ASSERT_NE(nullptr, ((ucc_team_t *)new_h[0])->sreq);
            ASSERT_EQ(UCC_OK, destroy_team_blocking(ctx[0], old_h[0]));
            EXPECT_TRUE(pool_id_is_free(ctx[0], old_id));
        }
        status[0] = status[1] = UCC_INPROGRESS;
        for (k = 0; k < 100000 && (status[0] == UCC_INPROGRESS ||
                                   status[1] == UCC_INPROGRESS); k++) {
            for (i = 0; i < 2; i++) {
                ucc_context_progress(ctx[i]);
                if (status[i] == UCC_INPROGRESS) {
                    status[i] = ucc_team_create_test(handle[i]);
                }
            }
        }
        ASSERT_EQ(UCC_OK, status[0]);
        ASSERT_EQ(UCC_OK, status[1]);
        if (round == 0) {
            old_id = ((ucc_team_t *)old_h[0])->id;
            ASSERT_FALSE(pool_id_is_free(ctx[0], old_id));
        }
    }
    EXPECT_NE(old_id, ((ucc_team_t *)new_h[0])->id);
    EXPECT_EQ(((ucc_team_t *)new_h[0])->id, ((ucc_team_t *)new_h[1])->id);
    EXPECT_TRUE(pool_id_is_free(ctx[0], old_id))
        << "the reduced pool overwrote an id released meanwhile";
    ASSERT_EQ(UCC_OK, destroy_team_blocking(ctx[1], old_h[1]));
    EXPECT_TRUE(pool_id_is_free(ctx[1], old_id));
    for (i = 0; i < 2; i++) {
        EXPECT_EQ(UCC_OK, destroy_team_blocking(ctx[i], new_h[i]));
    }
}

/* MAX_SIZE=0 keeps the cache object but never retains or derives a team */
UCC_TEST_F(test_team_cache_integration, knob_max_size_zero)
{
    ScopedEnv max_guard("UCC_TEAM_CACHE_MAX_SIZE");
    UccJob    job(
        3,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y"),
         ucc_env_var_t("UCC_TEAM_CACHE_MAX_SIZE", "0")});
    ucc_team_cache_t *cache;
    int               i;

    for (i = 0; i < 3; i++) {
        UccTeam_h t1 = id_team(job, 2, 2);
        UccTeam_h t2 = id_team(job, 2, 3);

        cache = ctx_ptr(t1, 0)->team_cache;
        ASSERT_NE(nullptr, cache);
        EXPECT_EQ(0u, cache->max_size);
        EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, team_ptr(t1, 0)->cache_state);
        EXPECT_EQ(0, team_ptr(t2, 0)->is_derived);
        run_barrier(t1);
        run_barrier(t2);
        EXPECT_EQ(0u, cache->size);
        EXPECT_EQ(0u, cache->stats.hits);
    }
}

/* MAX_SIZE=1: the first team keeps the only slot, later ones stay uncached */
UCC_TEST_F(test_team_cache_integration, knob_max_size_one)
{
    ScopedEnv max_guard("UCC_TEAM_CACHE_MAX_SIZE");
    UccJob    job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y"),
         ucc_env_var_t("UCC_TEAM_CACHE_MAX_SIZE", "1")});
    UccTeam_h         t1    = id_team(job, 2, 2);
    ucc_team_t       *p1    = team_ptr(t1, 0);
    ucc_context_t    *ctx0  = ctx_ptr(t1, 0);
    ucc_team_cache_t *cache = ctx0->team_cache;

    ASSERT_NE(nullptr, cache);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_LIVE, p1->cache_state);
    run_barrier(t1);
    t1.reset();
    EXPECT_TRUE(is_dormant(ctx0, p1));
    EXPECT_EQ(1u, cache->size);

    /* The dormant team is not evicted: another membership stays uncached */
    UccTeam_h t2 = id_team(job, 3, 3);

    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, team_ptr(t2, 0)->cache_state);
    EXPECT_TRUE(is_dormant(ctx0, p1));
    run_barrier(t2);
    t2.reset();
    EXPECT_EQ(1u, cache->size);

    /* And it is still there for its own membership */
    t1 = id_team(job, 2, 2);
    EXPECT_EQ(p1, team_ptr(t1, 0));
    run_barrier(t1);
}

/* DERIVED=n: a second team over a live membership is built from scratch */
UCC_TEST_F(test_team_cache_integration, knob_derived_off)
{
    ScopedEnv derived_guard("UCC_TEAM_CACHE_DERIVED");
    UccJob    job(
        3,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y"),
         ucc_env_var_t("UCC_TEAM_CACHE_DERIVED", "n")});
    UccTeam_h   t1 = id_team(job, 2, 2);
    UccTeam_h   t2 = id_team(job, 2, 3);
    ucc_team_t *p0 = team_ptr(t1, 0);
    ucc_team_t *d0 = team_ptr(t2, 0);

    EXPECT_EQ(0, d0->is_derived);
    EXPECT_NE(p0->artifacts, d0->artifacts);
    run_barrier(t2);
    run_barrier(t1);
    t2.reset();
    /* The dormant-reuse path is unaffected by the knob */
    t1.reset();
    t1 = id_team(job, 2, 2);
    EXPECT_EQ(p0, team_ptr(t1, 0));
    run_barrier(t1);
}

/* Cache on, no requested id: the team takes its id from the pool and is
   not retained. */
UCC_TEST_F(test_team_cache_integration, no_id_stays_uncached)
{
    UccJob job(
        3,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "y")});
    UccTeam_h         n1    = job.create_team(2, /*use_team_ep_map=*/true);
    ucc_team_cache_t *cache = ctx_ptr(n1, 0)->team_cache;

    ASSERT_NE(nullptr, cache);
    EXPECT_EQ(UCC_TEAM_CACHE_STATE_NONE, team_ptr(n1, 0)->cache_state);
    EXPECT_EQ(0u, cache->size);
    EXPECT_EQ(0u, cache->stats.lookups);
    EXPECT_EQ(0u, cache->stats.inserts);
    run_barrier(n1);
    n1.reset();
    EXPECT_TRUE(ucc_list_is_empty(&cache->dormant));

    UccTeam_h n2 = job.create_team(2, /*use_team_ep_map=*/true);
    run_barrier(n2);
}
