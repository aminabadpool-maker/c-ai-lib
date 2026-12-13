CC      ?= gcc
CFLAGS  ?= -std=c11 -Wall -Wextra -Werror -O3
LDFLAGS ?= -lm

TARGET      = c_ai_demo
TEST_BIN    = tests/test_c_ai
STRESS_BIN  = tests/test_stress
SRCS        = main.c c_ai.c
OBJS        = $(SRCS:.c=.o)
TEST_SRCS   = tests/test_c_ai.c c_ai.c
STRESS_SRCS = tests/test_stress.c c_ai.c

.PHONY: all test stress clean check-arch

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c c_ai.h
	$(CC) $(CFLAGS) -c $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)
	@rm -f $(TEST_BIN)

$(TEST_BIN): $(TEST_SRCS) c_ai.h
	$(CC) $(CFLAGS) -I. -o $@ $(TEST_SRCS) $(LDFLAGS)

stress: $(STRESS_BIN)
	./$(STRESS_BIN)
	@rm -f $(STRESS_BIN)

$(STRESS_BIN): $(STRESS_SRCS) c_ai.h
	$(CC) $(CFLAGS) -I. -o $@ $(STRESS_SRCS) $(LDFLAGS)

check-arch:
	@echo "Architecture: $(shell uname -m)"
	@echo "OS Kernel   : $(shell uname -s) $(shell uname -r)"
	@echo "Compiler    : $(shell $(CC) --version | head -n 1)"

clean:
	rm -f $(OBJS) $(TARGET) $(TEST_BIN) $(STRESS_BIN) roundtrip_model.cai corrupt_test.cai stress_model.cai
