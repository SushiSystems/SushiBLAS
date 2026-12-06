/**************************************************************************/
/* test_rng_stream.cpp                                                    */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                SushiBLAS                               */
/*                https://github.com/SushiSystems/SushiBLAS               */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file test_rng_stream.cpp
 * @brief Tests RNGStream's reseed, offset reservation, thread safety and seed determinism.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstring>
#include <functional>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>
#include <SushiBLAS/test_runner/seeded_schedule.hpp>

#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/random/random.hpp>
using namespace SushiBLAS::Test;

namespace
{
    /// @brief Holds the seed the stream tests share.
    constexpr uint64_t K_SEED = 20261007;

    /// @brief Holds the number of offsets each thread reserves.
    constexpr int K_RESERVATIONS_PER_THREAD = 10000;

    /// @brief Holds the element count of the normal fill.
    constexpr int64_t K_FILL_SIZE = 4096;

    /// @brief Holds how many turns the reserver and the reseeder each take on a seeded schedule.
    constexpr size_t K_SCHEDULED_TURNS = 50;

    /// @brief Returns each position as its seed and its offset.
    std::vector<std::pair<uint64_t, uint64_t>> as_pairs(const std::vector<SushiBLAS::RNGPosition>& positions)
    {
        std::vector<std::pair<uint64_t, uint64_t>> pairs;
        for (const SushiBLAS::RNGPosition& position : positions)
            pairs.emplace_back(position.seed, position.offset);
        return pairs;
    }

    /**
     * @brief Returns the positions the stream must hand out when its reservations and reseeds run in the given order.
     * @param order The task of each step: 0 reserves one offset, 1 reseeds, to K_SEED + 1 first and then back and forth.
     */
    std::vector<std::pair<uint64_t, uint64_t>> expected_positions(const std::vector<size_t>& order)
    {
        std::vector<std::pair<uint64_t, uint64_t>> positions;
        uint64_t seed = K_SEED;
        uint64_t offset = 0;
        size_t reseeds = 0;
        for (const size_t task : order)
        {
            if (task == 0)
            {
                positions.emplace_back(seed, offset);
                ++offset;
            }
            else
            {
                seed = (reseeds % 2 == 0) ? K_SEED + 1 : K_SEED;
                offset = 0;
                ++reseeds;
            }
        }
        return positions;
    }

    /// @brief Reserves K_RESERVATIONS_PER_THREAD single offsets from @p stream into @p out.
    void reserve_many(SushiBLAS::RNGStream& stream, std::vector<uint64_t>& out)
    {
        out.reserve(K_RESERVATIONS_PER_THREAD);
        for (int i = 0; i < K_RESERVATIONS_PER_THREAD; ++i)
            out.push_back(stream.reserve(1).offset);
    }
}

class Medium_RngStreamTest : public SushiBLASTest
{
    protected:
        /// @brief Seeds the engine, fills a FLOAT32 tensor with normal samples and returns them.
        std::vector<float> normal_fill(uint64_t seed)
        {
            auto t = engine->create_tensor({K_FILL_SIZE});
            SushiBLAS::RandomOps(recorder(), engine->rng()).set_seed(seed);
            SushiBLAS::RandomOps(recorder(), engine->rng()).normal(t, 0.0, 1.0);
            recording->run().value();
            return read_tensor<float>(t);
        }
};

TEST(Small_RngStream, ReseedRewindsTheOffset)
{
    SushiBLAS::RNGStream stream;
    stream.reseed(K_SEED);
    (void)stream.reserve(5);
    (void)stream.reserve(3);

    stream.reseed(K_SEED + 1);

    const SushiBLAS::RNGPosition position = stream.reserve(1);
    EXPECT_EQ(stream.seed(), K_SEED + 1);
    EXPECT_EQ(position.seed, K_SEED + 1);
    EXPECT_EQ(position.offset, 0u);
}

TEST(Small_RngStream, ReserveReturnsConsecutiveDisjointRanges)
{
    SushiBLAS::RNGStream stream;
    stream.reseed(K_SEED);

    EXPECT_EQ(stream.reserve(4).offset, 0u);
    EXPECT_EQ(stream.reserve(1).offset, 4u);
    EXPECT_EQ(stream.reserve(10).offset, 5u);
    EXPECT_EQ(stream.reserve(1).offset, 15u);
}

TEST(Medium_RngStreamThreads, ConcurrentReservationsAreDistinct)
{
    SushiBLAS::RNGStream stream;
    stream.reseed(K_SEED);

    std::vector<uint64_t> first;
    std::vector<uint64_t> second;
    std::thread a(reserve_many, std::ref(stream), std::ref(first));
    std::thread b(reserve_many, std::ref(stream), std::ref(second));
    a.join();
    b.join();

    std::set<uint64_t> merged(first.begin(), first.end());
    merged.insert(second.begin(), second.end());
    EXPECT_EQ(merged.size(), static_cast<size_t>(2 * K_RESERVATIONS_PER_THREAD));
}

TEST(Small_RngStream, AReservationPairsTheSeedLiveAtItsTime)
{
    SushiBLAS::RNGStream stream;
    stream.reseed(K_SEED);

    const SushiBLAS::RNGPosition before = stream.reserve(2);
    stream.reseed(K_SEED + 1);
    const SushiBLAS::RNGPosition after = stream.reserve(1);

    EXPECT_EQ(before.seed, K_SEED);
    EXPECT_EQ(before.offset, 0u);
    EXPECT_EQ(after.seed, K_SEED + 1);
    EXPECT_EQ(after.offset, 0u);
}

/// @brief Runs a reserver and a reseeder of one stream on a seeded schedule, one seed at a time.
class Small_RngStreamSchedule : public ::testing::TestWithParam<uint64_t>
{

};

TEST_P(Small_RngStreamSchedule, EveryReservationPairsTheSeedAndOffsetOfTheStateItFound)
{
    SushiBLAS::RNGStream stream;
    stream.reseed(K_SEED);
    std::vector<SushiBLAS::RNGPosition> positions;
    SeededSchedule schedule(GetParam());
    schedule.add_task(K_SCHEDULED_TURNS, [&stream, &positions](size_t)
                      { positions.push_back(stream.reserve(1)); });
    schedule.add_task(K_SCHEDULED_TURNS, [&stream](size_t turn)
                      { stream.reseed(turn % 2 == 0 ? K_SEED + 1 : K_SEED); });

    schedule.run();

    EXPECT_EQ(as_pairs(positions), expected_positions(schedule.order()));
}

INSTANTIATE_TEST_SUITE_P(Seeds, Small_RngStreamSchedule,
                         ::testing::Values(uint64_t{1}, uint64_t{2}, uint64_t{3}, uint64_t{4}));

TEST(Medium_RngStreamThreads, ReseedRacingReservationsNeverPairsAForeignSeed)
{
    SushiBLAS::RNGStream stream;
    stream.reseed(K_SEED);

    std::vector<SushiBLAS::RNGPosition> positions;
    positions.reserve(K_RESERVATIONS_PER_THREAD);
    std::thread reserver([&stream, &positions]()
    {
        for (int i = 0; i < K_RESERVATIONS_PER_THREAD; ++i)
            positions.push_back(stream.reserve(1));
    });
    std::thread reseeder([&stream]()
    {
        for (int i = 0; i < K_RESERVATIONS_PER_THREAD; ++i)
            stream.reseed(i % 2 == 0 ? K_SEED + 1 : K_SEED);
    });
    reserver.join();
    reseeder.join();

    ASSERT_EQ(positions.size(), static_cast<size_t>(K_RESERVATIONS_PER_THREAD));
    for (const SushiBLAS::RNGPosition& position : positions)
        EXPECT_TRUE(position.seed == K_SEED || position.seed == K_SEED + 1)
            << "Seed " << position.seed << " is neither of the two seeds used.";
}

TEST_F(Medium_RngStreamTest, EqualSeedsGiveBitEqualNormalFills)
{
    const std::vector<float> first = normal_fill(K_SEED);
    const std::vector<float> second = normal_fill(K_SEED);

    ASSERT_EQ(first.size(), second.size());
    EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(float)), 0);
}
