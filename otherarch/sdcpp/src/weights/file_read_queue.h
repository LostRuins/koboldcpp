#ifndef __SD_WEIGHTS_FILE_READ_QUEUE_H__
#define __SD_WEIGHTS_FILE_READ_QUEUE_H__

#include <functional>
#include <memory>
#include <thread>

namespace sd::weights {
    class FileReadQueue {
        struct Job;
        struct State;

    public:
        class Ticket {
        public:
            Ticket() = default;
            Ticket(Ticket&&) noexcept = default;
            Ticket& operator=(Ticket&& other) noexcept;
            ~Ticket();

            explicit operator bool() const { return job_ != nullptr; }
            bool pending() const;
            bool queued() const;
            bool wait() const;
            // With wait disabled, leave a running read untouched and return false.
            bool reset(bool wait = true);

        private:
            friend class FileReadQueue;
            Ticket(std::shared_ptr<State> state, std::shared_ptr<Job> job);

            std::shared_ptr<State> state_;
            std::shared_ptr<Job> job_;
        };

        FileReadQueue();
        ~FileReadQueue();
        enum class Priority { Segment, Model };
        Ticket enqueue(std::function<bool()> read, Priority priority = Priority::Segment);

    private:
        static void run(State& state);

        std::shared_ptr<State> state_;
        std::thread worker_;
    };
}

#endif  // __SD_WEIGHTS_FILE_READ_QUEUE_H__
