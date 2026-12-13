CC      ?= gcc
CFLAGS  ?= -std=c11 -Wall -Wextra -Werror -O3
LDFLAGS ?= -lm

TARGET  = c_ai_demo
SRCS    = main.c c_ai.c
OBJS    = $(SRCS:.c=.o)

.PHONY: all clean check-arch

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c c_ai.h
	$(CC) $(CFLAGS) -c $< -o $@

check-arch:
	@echo "Architecture: $(shell uname -m)"
	@echo "OS Kernel   : $(shell uname -s) $(shell uname -r)"
	@echo "Compiler    : $(shell $(CC) --version | head -n 1)"

clean:
	rm -f $(OBJS) $(TARGET)
